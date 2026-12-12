// ============================================================================
// Aegis 2.0 - Monolithic Tournament UCI Chess Engine (C++17)
// Architecture:
//   - Fancy Magic Bitboards + 64-square Mailbox + 64-bit Incremental Zobrist
//   - Native Chess960 (FRC) with X-FEN & Shredder-FEN support
//   - PVS / NegaScout, Iterative Deepening, Aspiration Windows, QSearch
//   - Full X-Ray Static Exchange Evaluation (SEE), 7-Tier Move Ordering
//   - 4-Bucket Cache-Aligned Transposition Table (1..2048 MB)
//   - Check Extensions, RFP, Razoring, NMP, Futility, LMP, LMR, IIR
//   - Tapered PeSTO Evaluation + King Safety, Mobility, Pawn Structure, Mop-Up
//   - Async std::thread UCI Protocol + Adaptive Soft/Hard Time Management
//
// Compile:
//   g++ -O3 -march=native -flto -std=c++17 -pthread main.cpp -o aegis2
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace Aegis {

using U64 = std::uint64_t;
using U32 = std::uint32_t;
using U16 = std::uint16_t;
using U8  = std::uint8_t;

// ============================================================================
// 1. CONSTANTS, TYPES & BITBOARD UTILITIES
// ============================================================================

constexpr int MAX_PLY       = 128;
constexpr int MAX_MOVES     = 256;
constexpr int SCORE_INF     = 32000;
constexpr int SCORE_MATE    = 31000;
constexpr int SCORE_MATE_IN_MAX = SCORE_MATE - MAX_PLY;
constexpr int SCORE_NONE    = 32002;
constexpr int NO_SQ         = -1;

enum Color : int { WHITE = 0, BLACK = 1, COLOR_NB = 2 };

enum PieceType : int {
    PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, PT_NONE = 6
};

enum Piece : int {
    W_PAWN = 0, W_KNIGHT = 1, W_BISHOP = 2, W_ROOK = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_ROOK = 9, B_QUEEN = 10, B_KING = 11,
    NO_PIECE = 12
};

enum Square : int {
    A1 = 0,  B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8
};

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_B = FILE_A << 1;
constexpr U64 FILE_C = FILE_A << 2;
constexpr U64 FILE_D = FILE_A << 3;
constexpr U64 FILE_E = FILE_A << 4;
constexpr U64 FILE_F = FILE_A << 5;
constexpr U64 FILE_G = FILE_A << 6;
constexpr U64 FILE_H = FILE_A << 7;

constexpr U64 RANK_1 = 0x00000000000000FFULL;
constexpr U64 RANK_2 = RANK_1 << 8;
constexpr U64 RANK_3 = RANK_1 << 16;
constexpr U64 RANK_4 = RANK_1 << 24;
constexpr U64 RANK_5 = RANK_1 << 32;
constexpr U64 RANK_6 = RANK_1 << 40;
constexpr U64 RANK_7 = RANK_1 << 48;
constexpr U64 RANK_8 = RANK_1 << 56;

constexpr U64 LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;
constexpr U64 DARK_SQUARES  = 0xAA55AA55AA55AA55ULL;

constexpr const char* STARTPOS_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

inline constexpr Color operator~(Color c) { return static_cast<Color>(c ^ 1); }
inline constexpr int fileOf(int sq) { return sq & 7; }
inline constexpr int rankOf(int sq) { return sq >> 3; }
inline constexpr int makeSq(int f, int r) { return (r << 3) | f; }
inline constexpr int relRank(Color c, int sq) { return (c == WHITE) ? rankOf(sq) : (7 - rankOf(sq)); }
inline constexpr Piece makePiece(Color c, PieceType pt) { return static_cast<Piece>(c * 6 + pt); }
inline constexpr Color colorOf(Piece p) { return static_cast<Color>(p >= B_PAWN ? BLACK : WHITE); }
inline constexpr PieceType typeOf(Piece p) {
    return (p == NO_PIECE) ? PT_NONE : static_cast<PieceType>(p >= B_PAWN ? (p - 6) : p);
}

inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int popLsb(U64& b) {
    int sq = __builtin_ctzll(b);
    b &= b - 1;
    return sq;
}

inline int manhattanDist(int sq1, int sq2) {
    return std::abs(fileOf(sq1) - fileOf(sq2)) + std::abs(rankOf(sq1) - rankOf(sq2));
}

inline U64 nowMs() {
    using Clock = std::chrono::steady_clock;
    return static_cast<U64>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now().time_since_epoch()).count());
}

// ============================================================================
// 2. MOVE ENCODING
// ============================================================================

using Move = U32;
constexpr Move MOVE_NONE = 0;

enum MoveFlag : U32 {
    FLAG_QUIET       = 0,
    FLAG_DOUBLE_PAWN = 1,
    FLAG_CASTLE_KS   = 2,
    FLAG_CASTLE_QS   = 3,
    FLAG_CAPTURE     = 4,
    FLAG_EP          = 5,
    FLAG_PROMO_N     = 8,
    FLAG_PROMO_B     = 9,
    FLAG_PROMO_R     = 10,
    FLAG_PROMO_Q     = 11,
    FLAG_PROMO_CAP_N = 12,
    FLAG_PROMO_CAP_B = 13,
    FLAG_PROMO_CAP_R = 14,
    FLAG_PROMO_CAP_Q = 15
};

inline constexpr Move makeMove(int from, int to, U32 flag = FLAG_QUIET) {
    return static_cast<Move>((from & 63) | ((to & 63) << 6) | ((flag & 15) << 12));
}

inline constexpr int moveFrom(Move m) { return static_cast<int>(m & 63U); }
inline constexpr int moveTo(Move m) { return static_cast<int>((m >> 6) & 63U); }
inline constexpr U32 moveFlag(Move m) { return (m >> 12) & 15U; }
inline constexpr bool isCapture(Move m) { return (moveFlag(m) & 4U) != 0; }
inline constexpr bool isPromotion(Move m) { return (moveFlag(m) & 8U) != 0; }
inline constexpr bool isCastle(Move m) {
    U32 f = moveFlag(m);
    return f == FLAG_CASTLE_KS || f == FLAG_CASTLE_QS;
}
inline constexpr PieceType promoType(Move m) {
    return static_cast<PieceType>((moveFlag(m) & 3U) + KNIGHT);
}

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;
    inline void push(Move m) { moves[count++] = m; }
};

inline std::string sqToStr(int sq) {
    if (sq < 0 || sq > 63) return "-";
    std::string s(2, ' ');
    s[0] = static_cast<char>('a' + fileOf(sq));
    s[1] = static_cast<char>('1' + rankOf(sq));
    return s;
}

inline std::string moveToUCI(Move m, bool chess960) {
    if (m == MOVE_NONE) return "0000";
    int from = moveFrom(m);
    int to = moveTo(m);
    U32 flag = moveFlag(m);

    if (flag == FLAG_CASTLE_KS || flag == FLAG_CASTLE_QS) {
        if (!chess960) {
            int r = rankOf(from);
            to = (flag == FLAG_CASTLE_KS) ? makeSq(6, r) : makeSq(2, r);
        }
        return sqToStr(from) + sqToStr(to);
    }

    std::string res = sqToStr(from) + sqToStr(to);
    if (isPromotion(m)) {
        static constexpr char PROMO_CHARS[4] = { 'n', 'b', 'r', 'q' };
        res.push_back(PROMO_CHARS[flag & 3U]);
    }
    return res;
}

// ============================================================================
// 3. FANCY MAGIC BITBOARDS & ATTACK TABLES
// ============================================================================

struct Magic {
    U64 mask;
    U64 magic;
    U64* attacks;
    int shift;
};

static U64 knightAttacksTbl[64];
static U64 kingAttacksTbl[64];
static U64 pawnAttacksTbl[2][64];

static Magic rookMagics[64];
static Magic bishopMagics[64];
static U64 rookAttackTable[102400];
static U64 bishopAttackTable[5248];

struct FastRng {
    U64 state;
    explicit FastRng(U64 seed) : state(seed) {}
    inline U64 next() {
        U64 x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline U64 sparse() { return next() & next() & next(); }
};

static U64 rookMask(int sq) {
    U64 mask = 0ULL;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1; rr <= 6; ++rr) mask |= (1ULL << makeSq(f, rr));
    for (int rr = r - 1; rr >= 1; --rr) mask |= (1ULL << makeSq(f, rr));
    for (int ff = f + 1; ff <= 6; ++ff) mask |= (1ULL << makeSq(ff, r));
    for (int ff = f - 1; ff >= 1; --ff) mask |= (1ULL << makeSq(ff, r));
    return mask;
}

static U64 bishopMask(int sq) {
    U64 mask = 0ULL;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1, ff = f + 1; rr <= 6 && ff <= 6; ++rr, ++ff) mask |= (1ULL << makeSq(ff, rr));
    for (int rr = r + 1, ff = f - 1; rr <= 6 && ff >= 1; ++rr, --ff) mask |= (1ULL << makeSq(ff, rr));
    for (int rr = r - 1, ff = f + 1; rr >= 1 && ff <= 6; --rr, ++ff) mask |= (1ULL << makeSq(ff, rr));
    for (int rr = r - 1, ff = f - 1; rr >= 1 && ff >= 1; --rr, --ff) mask |= (1ULL << makeSq(ff, rr));
    return mask;
}

static U64 rookAttacksSlow(int sq, U64 occ) {
    U64 att = 0ULL;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1; rr <= 7; ++rr) { U64 b = 1ULL << makeSq(f, rr); att |= b; if (occ & b) break; }
    for (int rr = r - 1; rr >= 0; --rr) { U64 b = 1ULL << makeSq(f, rr); att |= b; if (occ & b) break; }
    for (int ff = f + 1; ff <= 7; ++ff) { U64 b = 1ULL << makeSq(ff, r); att |= b; if (occ & b) break; }
    for (int ff = f - 1; ff >= 0; --ff) { U64 b = 1ULL << makeSq(ff, r); att |= b; if (occ & b) break; }
    return att;
}

static U64 bishopAttacksSlow(int sq, U64 occ) {
    U64 att = 0ULL;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1, ff = f + 1; rr <= 7 && ff <= 7; ++rr, ++ff) { U64 b = 1ULL << makeSq(ff, rr); att |= b; if (occ & b) break; }
    for (int rr = r + 1, ff = f - 1; rr <= 7 && ff >= 0; ++rr, --ff) { U64 b = 1ULL << makeSq(ff, rr); att |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f + 1; rr >= 0 && ff <= 7; --rr, ++ff) { U64 b = 1ULL << makeSq(ff, rr); att |= b; if (occ & b) break; }
    for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; --rr, --ff) { U64 b = 1ULL << makeSq(ff, rr); att |= b; if (occ & b) break; }
    return att;
}

static void initMagicForType(bool isBishop) {
    FastRng rng(isBishop ? 0x5D3F1A7B9C4E2081ULL : 0x91E4C73B2A8F6105ULL);
    U64 occupancies[4096];
    U64 refAttacks[4096];
    int epoch[4096];
    std::memset(epoch, 0, sizeof(epoch));
    int currentEpoch = 0;

    U64* tablePtr = isBishop ? bishopAttackTable : rookAttackTable;
    Magic* magics = isBishop ? bishopMagics : rookMagics;

    for (int sq = 0; sq < 64; ++sq) {
        U64 mask = isBishop ? bishopMask(sq) : rookMask(sq);
        int bits = popcount(mask);
        int shift = 64 - bits;
        int size = 1 << bits;

        // Carry-Rippler enumeration of all occupancy subsets
        U64 sub = 0ULL;
        int count = 0;
        do {
            occupancies[count] = sub;
            refAttacks[count] = isBishop ? bishopAttacksSlow(sq, sub) : rookAttacksSlow(sq, sub);
            ++count;
            sub = (sub - mask) & mask;
        } while (sub);

        magics[sq].mask = mask;
        magics[sq].shift = shift;
        magics[sq].attacks = tablePtr;

        for (;;) {
            U64 magic = rng.sparse();
            if (__builtin_popcountll((mask * magic) & 0xFF00000000000000ULL) < 6) continue;

            ++currentEpoch;
            if (currentEpoch == 0) {
                std::memset(epoch, 0, sizeof(epoch));
                currentEpoch = 1;
            }

            bool fail = false;
            for (int i = 0; i < count; ++i) {
                int idx = static_cast<int>((occupancies[i] * magic) >> shift);
                if (epoch[idx] < currentEpoch) {
                    epoch[idx] = currentEpoch;
                    tablePtr[idx] = refAttacks[i];
                } else if (tablePtr[idx] != refAttacks[i]) {
                    fail = true;
                    break;
                }
            }

            if (!fail) {
                magics[sq].magic = magic;
                break;
            }
        }

        tablePtr += size;
    }
}

inline U64 rookAttacks(int sq, U64 occ) {
    const Magic& m = rookMagics[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}

inline U64 bishopAttacks(int sq, U64 occ) {
    const Magic& m = bishopMagics[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}

inline U64 queenAttacks(int sq, U64 occ) {
    return rookAttacks(sq, occ) | bishopAttacks(sq, occ);
}

static void initLeaperAttacks() {
    for (int sq = 0; sq < 64; ++sq) {
        U64 b = 1ULL << sq;
        int r = rankOf(sq), f = fileOf(sq);

        // Pawn attacks (squares attacked BY a pawn on sq)
        pawnAttacksTbl[WHITE][sq] = ((b & ~FILE_A) << 7) | ((b & ~FILE_H) << 9);
        pawnAttacksTbl[BLACK][sq] = ((b & ~FILE_A) >> 9) | ((b & ~FILE_H) >> 7);

        // Knight attacks
        static constexpr int ND[8][2] = {
            {-2,-1}, {-2, 1}, {-1,-2}, {-1, 2},
            { 1,-2}, { 1, 2}, { 2,-1}, { 2, 1}
        };
        U64 nAtt = 0ULL;
        for (int i = 0; i < 8; ++i) {
            int nr = r + ND[i][0], nf = f + ND[i][1];
            if (nr >= 0 && nr <= 7 && nf >= 0 && nf <= 7) nAtt |= (1ULL << makeSq(nf, nr));
        }
        knightAttacksTbl[sq] = nAtt;

        // King attacks
        U64 kAtt = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr <= 7 && nf >= 0 && nf <= 7) kAtt |= (1ULL << makeSq(nf, nr));
            }
        }
        kingAttacksTbl[sq] = kAtt;
    }
}

// ============================================================================
// 4. ZOBRIST HASHING
// ============================================================================

static U64 zobristPiece[12][64];
static U64 zobristSide;
static U64 zobristCastle[2][8]; // Exact rook file per color (native Chess960)
static U64 zobristEp[8];

static void initZobrist() {
    FastRng rng(0xA3E91B5C7F204D83ULL);
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq)
            zobristPiece[p][sq] = rng.next();
    zobristSide = rng.next();
    for (int c = 0; c < 2; ++c)
        for (int f = 0; f < 8; ++f)
            zobristCastle[c][f] = rng.next();
    for (int f = 0; f < 8; ++f)
        zobristEp[f] = rng.next();
}

// ============================================================================
// 5. POSITION REPRESENTATION, CHESS960 & MOVE EXECUTION
// ============================================================================

struct StateInfo {
    U64   key;
    int   epSq;
    int   halfMoveClock;
    int   castleRookSq[2][2]; // [color][0=KS, 1=QS], NO_SQ if lost
    Piece capturedPiece;
};

struct Position {
    U64   bb[12];
    U64   occ[3];        // [WHITE], [BLACK], [2] = all
    Piece board[64];
    int   kingSq[2];
    int   castleRookSq[2][2]; // [WHITE/BLACK][0=KS, 1=QS]
    int   epSq;
    int   halfMoveClock;
    int   fullMoveNumber;
    Color stm;
    U64   key;

    Position() { clear(); }

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        std::memset(occ, 0, sizeof(occ));
        for (int sq = 0; sq < 64; ++sq) board[sq] = NO_PIECE;
        kingSq[WHITE] = kingSq[BLACK] = NO_SQ;
        castleRookSq[WHITE][0] = castleRookSq[WHITE][1] = NO_SQ;
        castleRookSq[BLACK][0] = castleRookSq[BLACK][1] = NO_SQ;
        epSq = NO_SQ;
        halfMoveClock = 0;
        fullMoveNumber = 1;
        stm = WHITE;
        key = 0ULL;
    }

    inline void putPiece(Piece p, int sq) {
        U64 b = 1ULL << sq;
        Color c = colorOf(p);
        bb[p] |= b;
        occ[c] |= b;
        occ[2] |= b;
        board[sq] = p;
        key ^= zobristPiece[p][sq];
        if (typeOf(p) == KING) kingSq[c] = sq;
    }

    inline void removePiece(int sq) {
        Piece p = board[sq];
        U64 b = 1ULL << sq;
        Color c = colorOf(p);
        bb[p] ^= b;
        occ[c] ^= b;
        occ[2] ^= b;
        board[sq] = NO_PIECE;
        key ^= zobristPiece[p][sq];
    }

    inline void clearCastleRight(Color c, int wing) {
        int rSq = castleRookSq[c][wing];
        if (rSq != NO_SQ) {
            key ^= zobristCastle[c][fileOf(rSq)];
            castleRookSq[c][wing] = NO_SQ;
        }
    }

    inline bool hasNonPawnMaterial(Color c) const {
        return (bb[makePiece(c, KNIGHT)] | bb[makePiece(c, BISHOP)] |
                bb[makePiece(c, ROOK)]   | bb[makePiece(c, QUEEN)]) != 0ULL;
    }

    inline bool isSquareAttacked(int sq, Color by, U64 occupied) const {
        if (pawnAttacksTbl[~by][sq] & bb[makePiece(by, PAWN)]) return true;
        if (knightAttacksTbl[sq] & bb[makePiece(by, KNIGHT)]) return true;
        if (kingAttacksTbl[sq] & bb[makePiece(by, KING)]) return true;
        U64 bq = bb[makePiece(by, BISHOP)] | bb[makePiece(by, QUEEN)];
        if (bq && (bishopAttacks(sq, occupied) & bq)) return true;
        U64 rq = bb[makePiece(by, ROOK)] | bb[makePiece(by, QUEEN)];
        if (rq && (rookAttacks(sq, occupied) & rq)) return true;
        return false;
    }

    inline bool isSquareAttacked(int sq, Color by) const {
        return isSquareAttacked(sq, by, occ[2]);
    }

    inline bool inCheck(Color c) const {
        return isSquareAttacked(kingSq[c], ~c, occ[2]);
    }

    inline U64 attackersTo(int sq, U64 occupied) const {
        U64 att = 0ULL;
        att |= pawnAttacksTbl[BLACK][sq] & bb[W_PAWN];
        att |= pawnAttacksTbl[WHITE][sq] & bb[B_PAWN];
        att |= knightAttacksTbl[sq] & (bb[W_KNIGHT] | bb[B_KNIGHT]);
        att |= kingAttacksTbl[sq] & (bb[W_KING] | bb[B_KING]);
        att |= bishopAttacks(sq, occupied) & (bb[W_BISHOP] | bb[B_BISHOP] | bb[W_QUEEN] | bb[B_QUEEN]);
        att |= rookAttacks(sq, occupied) & (bb[W_ROOK] | bb[B_ROOK] | bb[W_QUEEN] | bb[B_QUEEN]);
        return att;
    }

    bool setFEN(const std::string& fen) {
        clear();
        std::istringstream iss(fen);
        std::string placement, sideStr, castleStr, epStr;
        if (!(iss >> placement >> sideStr)) return false;
        if (!(iss >> castleStr)) castleStr = "-";
        if (!(iss >> epStr)) epStr = "-";
        if (!(iss >> halfMoveClock)) halfMoveClock = 0;
        if (!(iss >> fullMoveNumber)) fullMoveNumber = 1;

        int r = 7, f = 0;
        for (char ch : placement) {
            if (ch == '/') {
                --r;
                f = 0;
            } else if (ch >= '1' && ch <= '8') {
                f += (ch - '0');
            } else {
                Piece p = NO_PIECE;
                switch (ch) {
                    case 'P': p = W_PAWN;   break;
                    case 'N': p = W_KNIGHT; break;
                    case 'B': p = W_BISHOP; break;
                    case 'R': p = W_ROOK;   break;
                    case 'Q': p = W_QUEEN;  break;
                    case 'K': p = W_KING;   break;
                    case 'p': p = B_PAWN;   break;
                    case 'n': p = B_KNIGHT; break;
                    case 'b': p = B_BISHOP; break;
                    case 'r': p = B_ROOK;   break;
                    case 'q': p = B_QUEEN;  break;
                    case 'k': p = B_KING;   break;
                    default: break;
                }
                if (p != NO_PIECE && r >= 0 && r <= 7 && f >= 0 && f <= 7) {
                    putPiece(p, makeSq(f, r));
                    ++f;
                }
            }
        }

        stm = (sideStr == "b" || sideStr == "B") ? BLACK : WHITE;
        if (stm == BLACK) key ^= zobristSide;

        // Parse classic FEN, X-FEN, and Shredder-FEN castling rights
        if (castleStr != "-") {
            for (char ch : castleStr) {
                if (ch == 'K' && kingSq[WHITE] != NO_SQ) {
                    int kf = fileOf(kingSq[WHITE]);
                    for (int rf = 7; rf > kf; --rf) {
                        if (board[makeSq(rf, 0)] == W_ROOK) {
                            castleRookSq[WHITE][0] = makeSq(rf, 0);
                            break;
                        }
                    }
                } else if (ch == 'Q' && kingSq[WHITE] != NO_SQ) {
                    int kf = fileOf(kingSq[WHITE]);
                    for (int rf = 0; rf < kf; ++rf) {
                        if (board[makeSq(rf, 0)] == W_ROOK) {
                            castleRookSq[WHITE][1] = makeSq(rf, 0);
                            break;
                        }
                    }
                } else if (ch == 'k' && kingSq[BLACK] != NO_SQ) {
                    int kf = fileOf(kingSq[BLACK]);
                    for (int rf = 7; rf > kf; --rf) {
                        if (board[makeSq(rf, 7)] == B_ROOK) {
                            castleRookSq[BLACK][0] = makeSq(rf, 7);
                            break;
                        }
                    }
                } else if (ch == 'q' && kingSq[BLACK] != NO_SQ) {
                    int kf = fileOf(kingSq[BLACK]);
                    for (int rf = 0; rf < kf; ++rf) {
                        if (board[makeSq(rf, 7)] == B_ROOK) {
                            castleRookSq[BLACK][1] = makeSq(rf, 7);
                            break;
                        }
                    }
                } else if (ch >= 'A' && ch <= 'H' && kingSq[WHITE] != NO_SQ) {
                    int rf = ch - 'A';
                    int rSq = makeSq(rf, 0);
                    if (board[rSq] == W_ROOK) {
                        if (rf > fileOf(kingSq[WHITE])) castleRookSq[WHITE][0] = rSq;
                        else if (rf < fileOf(kingSq[WHITE])) castleRookSq[WHITE][1] = rSq;
                    }
                } else if (ch >= 'a' && ch <= 'h' && kingSq[BLACK] != NO_SQ) {
                    int rf = ch - 'a';
                    int rSq = makeSq(rf, 7);
                    if (board[rSq] == B_ROOK) {
                        if (rf > fileOf(kingSq[BLACK])) castleRookSq[BLACK][0] = rSq;
                        else if (rf < fileOf(kingSq[BLACK])) castleRookSq[BLACK][1] = rSq;
                    }
                }
            }
        }

        for (int c = 0; c < 2; ++c)
            for (int w = 0; w < 2; ++w)
                if (castleRookSq[c][w] != NO_SQ)
                    key ^= zobristCastle[c][fileOf(castleRookSq[c][w])];

        if (epStr != "-" && epStr.size() >= 2) {
            int ef = epStr[0] - 'a';
            int er = epStr[1] - '1';
            if (ef >= 0 && ef <= 7 && (er == 2 || er == 5)) {
                epSq = makeSq(ef, er);
                key ^= zobristEp[ef];
            }
        }

        return (kingSq[WHITE] != NO_SQ && kingSq[BLACK] != NO_SQ);
    }

    std::string getFEN(bool chess960) const {
        static constexpr char PCHARS[13] = "PNBRQKpnbrqk";
        std::ostringstream oss;
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                Piece p = board[makeSq(f, r)];
                if (p == NO_PIECE) {
                    ++empty;
                } else {
                    if (empty > 0) { oss << empty; empty = 0; }
                    oss << PCHARS[p];
                }
            }
            if (empty > 0) oss << empty;
            if (r > 0) oss << '/';
        }

        oss << (stm == WHITE ? " w " : " b ");

        std::string cstr;
        bool useShredder = chess960 ||
            (castleRookSq[WHITE][0] != NO_SQ && (kingSq[WHITE] != E1 || castleRookSq[WHITE][0] != H1)) ||
            (castleRookSq[WHITE][1] != NO_SQ && (kingSq[WHITE] != E1 || castleRookSq[WHITE][1] != A1)) ||
            (castleRookSq[BLACK][0] != NO_SQ && (kingSq[BLACK] != E8 || castleRookSq[BLACK][0] != H8)) ||
            (castleRookSq[BLACK][1] != NO_SQ && (kingSq[BLACK] != E8 || castleRookSq[BLACK][1] != A8));

        if (useShredder) {
            if (castleRookSq[WHITE][0] != NO_SQ) cstr.push_back(static_cast<char>('A' + fileOf(castleRookSq[WHITE][0])));
            if (castleRookSq[WHITE][1] != NO_SQ) cstr.push_back(static_cast<char>('A' + fileOf(castleRookSq[WHITE][1])));
            if (castleRookSq[BLACK][0] != NO_SQ) cstr.push_back(static_cast<char>('a' + fileOf(castleRookSq[BLACK][0])));
            if (castleRookSq[BLACK][1] != NO_SQ) cstr.push_back(static_cast<char>('a' + fileOf(castleRookSq[BLACK][1])));
        } else {
            if (castleRookSq[WHITE][0] != NO_SQ) cstr.push_back('K');
            if (castleRookSq[WHITE][1] != NO_SQ) cstr.push_back('Q');
            if (castleRookSq[BLACK][0] != NO_SQ) cstr.push_back('k');
            if (castleRookSq[BLACK][1] != NO_SQ) cstr.push_back('q');
        }
        oss << (cstr.empty() ? "-" : cstr);
        oss << ' ' << (epSq == NO_SQ ? "-" : sqToStr(epSq));
        oss << ' ' << halfMoveClock << ' ' << fullMoveNumber;
        return oss.str();
    }

    bool makeMove(Move m, StateInfo& st) {
        st.key = key;
        st.epSq = epSq;
        st.halfMoveClock = halfMoveClock;
        st.castleRookSq[0][0] = castleRookSq[0][0];
        st.castleRookSq[0][1] = castleRookSq[0][1];
        st.castleRookSq[1][0] = castleRookSq[1][0];
        st.castleRookSq[1][1] = castleRookSq[1][1];
        st.capturedPiece = NO_PIECE;

        Color us = stm;
        Color them = ~us;
        int from = moveFrom(m);
        int to = moveTo(m);
        U32 flag = moveFlag(m);
        Piece moved = board[from];

        // Clear old en passant hash
        if (epSq != NO_SQ) {
            key ^= zobristEp[fileOf(epSq)];
            epSq = NO_SQ;
        }

        ++halfMoveClock;
        if (us == BLACK) ++fullMoveNumber;

        if (flag == FLAG_CASTLE_KS || flag == FLAG_CASTLE_QS) {
            // Native Chess960 two-step remove-then-place handles all square overlaps cleanly
            int rFrom = to;
            int kTo = (flag == FLAG_CASTLE_KS) ? (us == WHITE ? G1 : G8) : (us == WHITE ? C1 : C8);
            int rTo = (flag == FLAG_CASTLE_KS) ? (us == WHITE ? F1 : F8) : (us == WHITE ? D1 : D8);

            removePiece(from);
            removePiece(rFrom);
            putPiece(makePiece(us, KING), kTo);
            putPiece(makePiece(us, ROOK), rTo);

            clearCastleRight(us, 0);
            clearCastleRight(us, 1);
        } else {
            if (flag == FLAG_EP) {
                int capSq = (us == WHITE) ? (to - 8) : (to + 8);
                st.capturedPiece = board[capSq];
                removePiece(capSq);
                halfMoveClock = 0;
            } else if (isCapture(m)) {
                st.capturedPiece = board[to];
                removePiece(to);
                halfMoveClock = 0;
                if (to == castleRookSq[them][0]) clearCastleRight(them, 0);
                if (to == castleRookSq[them][1]) clearCastleRight(them, 1);
            }

            removePiece(from);
            if (isPromotion(m)) {
                putPiece(makePiece(us, promoType(m)), to);
                halfMoveClock = 0;
            } else {
                putPiece(moved, to);
            }

            if (typeOf(moved) == PAWN) {
                halfMoveClock = 0;
                if (flag == FLAG_DOUBLE_PAWN) {
                    epSq = (from + to) >> 1;
                    key ^= zobristEp[fileOf(epSq)];
                }
            } else if (typeOf(moved) == KING) {
                clearCastleRight(us, 0);
                clearCastleRight(us, 1);
            } else if (typeOf(moved) == ROOK) {
                if (from == castleRookSq[us][0]) clearCastleRight(us, 0);
                if (from == castleRookSq[us][1]) clearCastleRight(us, 1);
            }
        }

        stm = them;
        key ^= zobristSide;

        // Verify legality: our king must not be left in check
        if (isSquareAttacked(kingSq[us], them, occ[2])) {
            unmakeMove(m, st);
            return false;
        }
        return true;
    }

    void unmakeMove(Move m, const StateInfo& st) {
        stm = ~stm;
        Color us = stm;
        if (us == BLACK) --fullMoveNumber;

        int from = moveFrom(m);
        int to = moveTo(m);
        U32 flag = moveFlag(m);

        if (flag == FLAG_CASTLE_KS || flag == FLAG_CASTLE_QS) {
            int rFrom = to;
            int kTo = (flag == FLAG_CASTLE_KS) ? (us == WHITE ? G1 : G8) : (us == WHITE ? C1 : C8);
            int rTo = (flag == FLAG_CASTLE_KS) ? (us == WHITE ? F1 : F8) : (us == WHITE ? D1 : D8);

            removePiece(kTo);
            removePiece(rTo);
            putPiece(makePiece(us, KING), from);
            putPiece(makePiece(us, ROOK), rFrom);
        } else {
            Piece moved = isPromotion(m) ? makePiece(us, PAWN) : board[to];
            removePiece(to);
            putPiece(moved, from);

            if (flag == FLAG_EP) {
                int capSq = (us == WHITE) ? (to - 8) : (to + 8);
                putPiece(st.capturedPiece, capSq);
            } else if (st.capturedPiece != NO_PIECE) {
                putPiece(st.capturedPiece, to);
            }
        }

        key = st.key;
        epSq = st.epSq;
        halfMoveClock = st.halfMoveClock;
        castleRookSq[0][0] = st.castleRookSq[0][0];
        castleRookSq[0][1] = st.castleRookSq[0][1];
        castleRookSq[1][0] = st.castleRookSq[1][0];
        castleRookSq[1][1] = st.castleRookSq[1][1];
    }

    void makeNullMove(StateInfo& st) {
        st.key = key;
        st.epSq = epSq;
        st.halfMoveClock = halfMoveClock;
        st.capturedPiece = NO_PIECE;
        if (epSq != NO_SQ) {
            key ^= zobristEp[fileOf(epSq)];
            epSq = NO_SQ;
        }
        ++halfMoveClock;
        stm = ~stm;
        key ^= zobristSide;
    }

    void unmakeNullMove(const StateInfo& st) {
        stm = ~stm;
        key = st.key;
        epSq = st.epSq;
        halfMoveClock = st.halfMoveClock;
    }

    bool isInsufficientMaterial() const {
        if ((bb[W_PAWN] | bb[B_PAWN] | bb[W_ROOK] | bb[B_ROOK] | bb[W_QUEEN] | bb[B_QUEEN]) != 0ULL)
            return false;

        U64 knights = bb[W_KNIGHT] | bb[B_KNIGHT];
        U64 bishops = bb[W_BISHOP] | bb[B_BISHOP];
        int minorCount = popcount(knights | bishops);
        if (minorCount <= 1) return true; // K vs K, KN vs K, KB vs K

        // KB vs KB with same-colored bishops
        if (minorCount == 2 && knights == 0ULL &&
            popcount(bb[W_BISHOP]) == 1 && popcount(bb[B_BISHOP]) == 1) {
            bool allLight = (bishops & DARK_SQUARES) == 0ULL;
            bool allDark  = (bishops & LIGHT_SQUARES) == 0ULL;
            if (allLight || allDark) return true;
        }
        return false;
    }

    void printBoard(bool chess960) const {
        static constexpr char PCHARS[14] = "PNBRQKpnbrqk.";
        std::cout << "\n +---+---+---+---+---+---+---+---+\n";
        for (int r = 7; r >= 0; --r) {
            std::cout << " |";
            for (int f = 0; f < 8; ++f) {
                Piece p = board[makeSq(f, r)];
                char ch = (p == NO_PIECE) ? ' ' : PCHARS[p];
                std::cout << ' ' << ch << " |";
            }
            std::cout << ' ' << (r + 1) << "\n +---+---+---+---+---+---+---+---+\n";
        }
        std::cout << "   a   b   c   d   e   f   g   h\n\n";
        std::cout << "FEN:      " << getFEN(chess960) << "\n";
        std::cout << "Key:      0x" << std::hex << std::setw(16) << std::setfill('0') << key
                  << std::dec << std::setfill(' ') << "\n";
        std::cout << "Chess960: " << (chess960 ? "true" : "false") << "\n";
        std::cout << "Castling: W-KS=" << sqToStr(castleRookSq[WHITE][0])
                  << " W-QS=" << sqToStr(castleRookSq[WHITE][1])
                  << " B-KS=" << sqToStr(castleRookSq[BLACK][0])
                  << " B-QS=" << sqToStr(castleRookSq[BLACK][1]) << "\n\n";
    }
};

// ============================================================================
// 6. PSEUDO-LEGAL MOVE GENERATOR (STANDARD & NATIVE CHESS960)
// ============================================================================

static void generateMoves(const Position& pos, MoveList& list, bool capturesOnly = false) {
    list.count = 0;
    Color us = pos.stm;
    Color them = ~us;
    U64 ownOcc = pos.occ[us];
    U64 enemyOcc = pos.occ[them];
    U64 allOcc = pos.occ[2];
    U64 empty = ~allOcc;

    // 1. Pawns
    U64 pawns = pos.bb[makePiece(us, PAWN)];
    if (us == WHITE) {
        U64 promoRank = pawns & RANK_7;
        U64 nonPromo  = pawns & ~RANK_7;

        // Quiet single & double pushes (non-promotions)
        if (!capturesOnly) {
            U64 push1 = (nonPromo << 8) & empty;
            U64 push2 = ((push1 & RANK_3) << 8) & empty;
            while (push1) {
                int to = popLsb(push1);
                list.push(makeMove(to - 8, to, FLAG_QUIET));
            }
            while (push2) {
                int to = popLsb(push2);
                list.push(makeMove(to - 16, to, FLAG_DOUBLE_PAWN));
            }
        }

        // Non-promotion captures
        U64 capL = ((nonPromo & ~FILE_A) << 7) & enemyOcc;
        U64 capR = ((nonPromo & ~FILE_H) << 9) & enemyOcc;
        while (capL) { int to = popLsb(capL); list.push(makeMove(to - 7, to, FLAG_CAPTURE)); }
        while (capR) { int to = popLsb(capR); list.push(makeMove(to - 9, to, FLAG_CAPTURE)); }

        // Promotions (quiet + capture, included in capturesOnly for QSearch!)
        if (promoRank) {
            U64 pPush = (promoRank << 8) & empty;
            while (pPush) {
                int to = popLsb(pPush);
                list.push(makeMove(to - 8, to, FLAG_PROMO_Q));
                list.push(makeMove(to - 8, to, FLAG_PROMO_N));
                list.push(makeMove(to - 8, to, FLAG_PROMO_R));
                list.push(makeMove(to - 8, to, FLAG_PROMO_B));
            }
            U64 pCapL = ((promoRank & ~FILE_A) << 7) & enemyOcc;
            while (pCapL) {
                int to = popLsb(pCapL);
                list.push(makeMove(to - 7, to, FLAG_PROMO_CAP_Q));
                list.push(makeMove(to - 7, to, FLAG_PROMO_CAP_N));
                list.push(makeMove(to - 7, to, FLAG_PROMO_CAP_R));
                list.push(makeMove(to - 7, to, FLAG_PROMO_CAP_B));
            }
            U64 pCapR = ((promoRank & ~FILE_H) << 9) & enemyOcc;
            while (pCapR) {
                int to = popLsb(pCapR);
                list.push(makeMove(to - 9, to, FLAG_PROMO_CAP_Q));
                list.push(makeMove(to - 9, to, FLAG_PROMO_CAP_N));
                list.push(makeMove(to - 9, to, FLAG_PROMO_CAP_R));
                list.push(makeMove(to - 9, to, FLAG_PROMO_CAP_B));
            }
        }

        // En passant
        if (pos.epSq != NO_SQ) {
            U64 epAttackers = pawnAttacksTbl[BLACK][pos.epSq] & pawns;
            while (epAttackers) {
                int from = popLsb(epAttackers);
                list.push(makeMove(from, pos.epSq, FLAG_EP));
            }
        }
    } else {
        U64 promoRank = pawns & RANK_2;
        U64 nonPromo  = pawns & ~RANK_2;

        if (!capturesOnly) {
            U64 push1 = (nonPromo >> 8) & empty;
            U64 push2 = ((push1 & RANK_6) >> 8) & empty;
            while (push1) {
                int to = popLsb(push1);
                list.push(makeMove(to + 8, to, FLAG_QUIET));
            }
            while (push2) {
                int to = popLsb(push2);
                list.push(makeMove(to + 16, to, FLAG_DOUBLE_PAWN));
            }
        }

        U64 capL = ((nonPromo & ~FILE_A) >> 9) & enemyOcc;
        U64 capR = ((nonPromo & ~FILE_H) >> 7) & enemyOcc;
        while (capL) { int to = popLsb(capL); list.push(makeMove(to + 9, to, FLAG_CAPTURE)); }
        while (capR) { int to = popLsb(capR); list.push(makeMove(to + 7, to, FLAG_CAPTURE)); }

        if (promoRank) {
            U64 pPush = (promoRank >> 8) & empty;
            while (pPush) {
                int to = popLsb(pPush);
                list.push(makeMove(to + 8, to, FLAG_PROMO_Q));
                list.push(makeMove(to + 8, to, FLAG_PROMO_N));
                list.push(makeMove(to + 8, to, FLAG_PROMO_R));
                list.push(makeMove(to + 8, to, FLAG_PROMO_B));
            }
            U64 pCapL = ((promoRank & ~FILE_A) >> 9) & enemyOcc;
            while (pCapL) {
                int to = popLsb(pCapL);
                list.push(makeMove(to + 9, to, FLAG_PROMO_CAP_Q));
                list.push(makeMove(to + 9, to, FLAG_PROMO_CAP_N));
                list.push(makeMove(to + 9, to, FLAG_PROMO_CAP_R));
                list.push(makeMove(to + 9, to, FLAG_PROMO_CAP_B));
            }
            U64 pCapR = ((promoRank & ~FILE_H) >> 7) & enemyOcc;
            while (pCapR) {
                int to = popLsb(pCapR);
                list.push(makeMove(to + 7, to, FLAG_PROMO_CAP_Q));
                list.push(makeMove(to + 7, to, FLAG_PROMO_CAP_N));
                list.push(makeMove(to + 7, to, FLAG_PROMO_CAP_R));
                list.push(makeMove(to + 7, to, FLAG_PROMO_CAP_B));
            }
        }

        if (pos.epSq != NO_SQ) {
            U64 epAttackers = pawnAttacksTbl[WHITE][pos.epSq] & pawns;
            while (epAttackers) {
                int from = popLsb(epAttackers);
                list.push(makeMove(from, pos.epSq, FLAG_EP));
            }
        }
    }

    U64 targetMask = capturesOnly ? enemyOcc : ~ownOcc;

    // 2. Knights
    U64 knights = pos.bb[makePiece(us, KNIGHT)];
    while (knights) {
        int from = popLsb(knights);
        U64 att = knightAttacksTbl[from] & targetMask;
        while (att) {
            int to = popLsb(att);
            list.push(makeMove(from, to, (enemyOcc & (1ULL << to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 3. Bishops
    U64 bishops = pos.bb[makePiece(us, BISHOP)];
    while (bishops) {
        int from = popLsb(bishops);
        U64 att = bishopAttacks(from, allOcc) & targetMask;
        while (att) {
            int to = popLsb(att);
            list.push(makeMove(from, to, (enemyOcc & (1ULL << to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 4. Rooks
    U64 rooks = pos.bb[makePiece(us, ROOK)];
    while (rooks) {
        int from = popLsb(rooks);
        U64 att = rookAttacks(from, allOcc) & targetMask;
        while (att) {
            int to = popLsb(att);
            list.push(makeMove(from, to, (enemyOcc & (1ULL << to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 5. Queens
    U64 queens = pos.bb[makePiece(us, QUEEN)];
    while (queens) {
        int from = popLsb(queens);
        U64 att = queenAttacks(from, allOcc) & targetMask;
        while (att) {
            int to = popLsb(att);
            list.push(makeMove(from, to, (enemyOcc & (1ULL << to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 6. King
    int kFrom = pos.kingSq[us];
    U64 kAtt = kingAttacksTbl[kFrom] & targetMask;
    while (kAtt) {
        int to = popLsb(kAtt);
        list.push(makeMove(kFrom, to, (enemyOcc & (1ULL << to)) ? FLAG_CAPTURE : FLAG_QUIET));
    }

    // 7. Castling (Unified Standard + Native Chess960 / FRC)
    if (!capturesOnly) {
        for (int wing = 0; wing < 2; ++wing) {
            int rFrom = pos.castleRookSq[us][wing];
            if (rFrom == NO_SQ) continue;
            if (pos.board[rFrom] != makePiece(us, ROOK)) continue;

            int kTo = (wing == 0) ? (us == WHITE ? G1 : G8) : (us == WHITE ? C1 : C8);
            int rTo = (wing == 0) ? (us == WHITE ? F1 : F8) : (us == WHITE ? D1 : D8);

            // Check that all squares along both king and rook spans are empty (excluding kFrom & rFrom)
            U64 occWithoutKR = allOcc ^ (1ULL << kFrom) ^ (1ULL << rFrom);
            int kLo = std::min(kFrom, kTo), kHi = std::max(kFrom, kTo);
            int rLo = std::min(rFrom, rTo), rHi = std::max(rFrom, rTo);

            bool blocked = false;
            for (int sq = kLo; sq <= kHi; ++sq) {
                if (occWithoutKR & (1ULL << sq)) { blocked = true; break; }
            }
            if (blocked) continue;
            for (int sq = rLo; sq <= rHi; ++sq) {
                if (occWithoutKR & (1ULL << sq)) { blocked = true; break; }
            }
            if (blocked) continue;

            // King must not start in check, pass through check, or land in check
            bool attacked = false;
            for (int sq = kLo; sq <= kHi; ++sq) {
                if (pos.isSquareAttacked(sq, them, allOcc)) { attacked = true; break; }
            }
            if (attacked) continue;

            // Chess960 horizontal pin check: ensure removing rFrom does not expose kTo
            U64 postOcc = occWithoutKR | (1ULL << rTo);
            if (pos.isSquareAttacked(kTo, them, postOcc)) continue;

            list.push(makeMove(kFrom, rFrom, wing == 0 ? FLAG_CASTLE_KS : FLAG_CASTLE_QS));
        }
    }
}

static Move parseUCIMove(Position& pos, const std::string& moveStr, bool chess960) {
    std::string low = moveStr;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

    MoveList list;
    generateMoves(pos, list, false);
    StateInfo st;

    // Pass 1: exact match for active UCI_Chess960 mode
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (moveToUCI(m, chess960) == low) {
            if (pos.makeMove(m, st)) {
                pos.unmakeMove(m, st);
                return m;
            }
        }
    }
    // Pass 2: graceful fallback for alternate castling notation
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (isCastle(m) && moveToUCI(m, !chess960) == low) {
            if (pos.makeMove(m, st)) {
                pos.unmakeMove(m, st);
                return m;
            }
        }
    }
    return MOVE_NONE;
}

// ============================================================================
// 7. PERFT & DIVIDE VERIFICATION ENGINE
// ============================================================================

static U64 perftNodes(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;
    MoveList list;
    generateMoves(pos, list, false);
    StateInfo st;
    U64 total = 0ULL;
    if (depth == 1) {
        for (int i = 0; i < list.count; ++i) {
            if (pos.makeMove(list.moves[i], st)) {
                ++total;
                pos.unmakeMove(list.moves[i], st);
            }
        }
        return total;
    }
    for (int i = 0; i < list.count; ++i) {
        if (pos.makeMove(list.moves[i], st)) {
            total += perftNodes(pos, depth - 1);
            pos.unmakeMove(list.moves[i], st);
        }
    }
    return total;
}

static void runPerft(Position& pos, int depth, bool divideMode, bool chess960) {
    U64 t0 = nowMs();
    U64 total = 0ULL;

    if (divideMode && depth >= 1) {
        MoveList list;
        generateMoves(pos, list, false);
        StateInfo st;
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            if (pos.makeMove(m, st)) {
                U64 cnt = (depth == 1) ? 1ULL : perftNodes(pos, depth - 1);
                pos.unmakeMove(m, st);
                total += cnt;
                std::cout << moveToUCI(m, chess960) << ": " << cnt << "\n";
            }
        }
    } else {
        total = perftNodes(pos, depth);
    }

    U64 elapsed = std::max<U64>(1ULL, nowMs() - t0);
    U64 nps = (total * 1000ULL) / elapsed;
    std::cout << "\nNodes searched: " << total
              << " | Time: " << elapsed << " ms"
              << " | NPS: " << nps << "\n" << std::flush;
}

// ============================================================================
// 8. STATIC EXCHANGE EVALUATION (SEE WITH FULL X-RAY BATTERIES)
// ============================================================================

static constexpr int SEE_VAL[7] = { 100, 320, 330, 500, 900, 20000, 0 };

static int see(const Position& pos, Move m) {
    U32 flag = moveFlag(m);
    if (flag == FLAG_CASTLE_KS || flag == FLAG_CASTLE_QS) return 0;

    int from = moveFrom(m);
    int to = moveTo(m);
    Color us = pos.stm;
    Color them = ~us;

    PieceType movedPt = typeOf(pos.board[from]);
    PieceType capPt = (flag == FLAG_EP) ? PAWN : typeOf(pos.board[to]);

    int gain[32];
    int d = 0;

    int promoBonus = 0;
    PieceType placedPt = movedPt;
    if (isPromotion(m)) {
        placedPt = promoType(m);
        promoBonus = SEE_VAL[placedPt] - SEE_VAL[PAWN];
    }

    gain[0] = SEE_VAL[capPt] + promoBonus;

    U64 occ = pos.occ[2] ^ (1ULL << from);
    if (flag == FLAG_EP) {
        int capSq = (us == WHITE) ? (to - 8) : (to + 8);
        occ ^= (1ULL << capSq);
    }

    U64 diagSliders = pos.bb[W_BISHOP] | pos.bb[B_BISHOP] | pos.bb[W_QUEEN] | pos.bb[B_QUEEN];
    U64 orthSliders = pos.bb[W_ROOK]   | pos.bb[B_ROOK]   | pos.bb[W_QUEEN] | pos.bb[B_QUEEN];

    U64 attackers = pos.attackersTo(to, occ) & occ;
    Color stm = them;
    int nextVictim = SEE_VAL[placedPt];

    while (d < 30) {
        U64 stmAtt = attackers & pos.occ[stm];
        if (!stmAtt) break;

        // Pick Least Valuable Attacker (LVA)
        int lvaPt = PT_NONE;
        U64 lvaBB = 0ULL;
        for (int pt = PAWN; pt <= KING; ++pt) {
            U64 subset = stmAtt & pos.bb[makePiece(stm, static_cast<PieceType>(pt))];
            if (subset) {
                lvaPt = pt;
                lvaBB = subset & (~subset + 1ULL);
                break;
            }
        }
        if (lvaPt == PT_NONE) break;

        ++d;
        gain[d] = nextVictim - gain[d - 1];
        nextVictim = SEE_VAL[lvaPt];

        occ ^= lvaBB;
        // Discover hidden X-ray battery attackers behind removed piece
        if (lvaPt == PAWN || lvaPt == BISHOP || lvaPt == QUEEN)
            attackers |= bishopAttacks(to, occ) & diagSliders;
        if (lvaPt == ROOK || lvaPt == QUEEN)
            attackers |= rookAttacks(to, occ) & orthSliders;
        attackers &= occ;

        stm = ~stm;

        if (lvaPt == KING) {
            if (attackers & pos.occ[stm]) {
                ++d;
                gain[d] = SEE_VAL[KING] - gain[d - 1];
            }
            break;
        }
    }

    while (--d > 0) {
        gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    }
    return gain[0];
}

// ============================================================================
// 9. TAPERED EVALUATION (PeSTO + KING SAFETY + MOBILITY + PAWNS + MOP-UP)
// ============================================================================

static constexpr int MG_VALUE[6] = { 82, 337, 365, 477, 1025, 0 };
static constexpr int EG_VALUE[6] = { 94, 281, 297, 512,  936, 0 };
static constexpr int PHASE_WEIGHT[6] = { 0, 1, 1, 2, 4, 0 };

// Strictly 64 elements per table (visual order: rank 8 -> rank 1, files a -> h)
static constexpr int MG_PST[6][64] = {
    // PAWN MG (64)
    {
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    // KNIGHT MG (64)
    {
       -167, -89, -34, -49,  61, -97, -15,-107,
        -73, -41,  72,  36,  23,  62,   7, -17,
        -47,  60,  37,  65,  84, 129,  73,  44,
         -9,  17,  19,  53,  37,  69,  18,  22,
        -13,   4,  16,  13,  28,  19,  21,  -8,
        -23,  -9,  12,  10,  19,  17,  25, -16,
        -29, -53, -12,  -3,  -1,  18, -14, -19,
       -105, -21, -58, -33, -17, -28, -19, -23
    },
    // BISHOP MG (64)
    {
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    // ROOK MG (64)
    {
         32,  42,  32,  51,  63,   9,  31,  43,
         27,  32,  58,  62,  80,  67,  26,  44,
         -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26
    },
    // QUEEN MG (64)
    {
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    // KING MG (64)
    {
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

static constexpr int EG_PST[6][64] = {
    // PAWN EG (64)
    {
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    // KNIGHT EG (64)
    {
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    // BISHOP EG (64)
    {
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    // ROOK EG (64)
    {
         13,  10,  18,  15,  12,  12,   8,   5,
         11,  13,  13,  11,  -3,   3,   8,   3,
          7,   7,   7,   5,   4,  -3,  -5,  -3,
          4,   3,  13,   1,   2,   1,  -1,   2,
          3,   5,   8,   4,  -5,  -6,  -8, -11,
         -4,   0,  -5,  -1,  -7, -12,  -8, -16,
         -6,  -6,   0,   2,  -9,  -9, -11,  -3,
         -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    // QUEEN EG (64)
    {
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    // KING EG (64)
    {
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

// Center Manhattan Distance for Mop-Up evaluation (64 squares)
static constexpr int CENTER_DIST[64] = {
    6, 5, 4, 3, 3, 4, 5, 6,
    5, 4, 3, 2, 2, 3, 4, 5,
    4, 3, 2, 1, 1, 2, 3, 4,
    3, 2, 1, 0, 0, 1, 2, 3,
    3, 2, 1, 0, 0, 1, 2, 3,
    4, 3, 2, 1, 1, 2, 3, 4,
    5, 4, 3, 2, 2, 3, 4, 5,
    6, 5, 4, 3, 3, 4, 5, 6
};

// Precomputed positional evaluation masks
static U64 fileMaskTbl[8];
static U64 adjFileMaskTbl[8];
static U64 passedPawnMask[2][64];
static U64 outpostMask[2][64];
static U64 backwardSpanMask[2][64];
static U64 forwardFileMask[2][64];

static void initEvalTables() {
    for (int f = 0; f < 8; ++f) {
        fileMaskTbl[f] = FILE_A << f;
        adjFileMaskTbl[f] = 0ULL;
        if (f > 0) adjFileMaskTbl[f] |= (FILE_A << (f - 1));
        if (f < 7) adjFileMaskTbl[f] |= (FILE_A << (f + 1));
    }

    for (int sq = 0; sq < 64; ++sq) {
        int r = rankOf(sq), f = fileOf(sq);
        U64 wFwd = 0ULL, bFwd = 0ULL;
        for (int rr = r + 1; rr <= 7; ++rr) wFwd |= (RANK_1 << (rr * 8));
        for (int rr = r - 1; rr >= 0; --rr) bFwd |= (RANK_1 << (rr * 8));

        U64 spanFiles = fileMaskTbl[f] | adjFileMaskTbl[f];
        passedPawnMask[WHITE][sq] = wFwd & spanFiles;
        passedPawnMask[BLACK][sq] = bFwd & spanFiles;

        outpostMask[WHITE][sq] = wFwd & adjFileMaskTbl[f];
        outpostMask[BLACK][sq] = bFwd & adjFileMaskTbl[f];

        forwardFileMask[WHITE][sq] = wFwd & fileMaskTbl[f];
        forwardFileMask[BLACK][sq] = bFwd & fileMaskTbl[f];

        U64 wBack = 0ULL, bBack = 0ULL;
        for (int rr = 0; rr <= r; ++rr) wBack |= (RANK_1 << (rr * 8));
        for (int rr = r; rr <= 7; ++rr) bBack |= (RANK_1 << (rr * 8));
        backwardSpanMask[WHITE][sq] = wBack & adjFileMaskTbl[f];
        backwardSpanMask[BLACK][sq] = bBack & adjFileMaskTbl[f];
    }
}

struct EvalBreakdown {
    int mgScore;
    int egScore;
    int phase;
    int whiteEval;
    int stmEval;
};

static EvalBreakdown evaluateDetailed(const Position& pos) {
    int mg[2] = { 0, 0 };
    int eg[2] = { 0, 0 };
    int phase = 0;

    // Precompute pawn attacks & king zones for both colors
    U64 wPawns = pos.bb[W_PAWN];
    U64 bPawns = pos.bb[B_PAWN];
    U64 pawnAtt[2];
    pawnAtt[WHITE] = ((wPawns & ~FILE_A) << 7) | ((wPawns & ~FILE_H) << 9);
    pawnAtt[BLACK] = ((bPawns & ~FILE_A) >> 9) | ((bPawns & ~FILE_H) >> 7);

    U64 kingZone[2];
    for (int c = 0; c < 2; ++c) {
        int kSq = pos.kingSq[c];
        kingZone[c] = kingAttacksTbl[kSq] | (1ULL << kSq);
        if (c == WHITE && rankOf(kSq) < 6) kingZone[c] |= (kingZone[c] << 8);
        if (c == BLACK && rankOf(kSq) > 1) kingZone[c] |= (kingZone[c] >> 8);
    }

    int kingAttackUnits[2] = { 0, 0 };   // Attack units against color c's king
    int kingAttackersCnt[2] = { 0, 0 };  // Number of enemy pieces attacking color c's king

    static constexpr int PASSED_MG[8] = { 0,  6, 12, 22, 42,  75, 130, 0 };
    static constexpr int PASSED_EG[8] = { 0, 12, 22, 40, 75, 130, 210, 0 };

    for (int ci = 0; ci < 2; ++ci) {
        Color us = static_cast<Color>(ci);
        Color them = ~us;
        U64 ownPawns = pos.bb[makePiece(us, PAWN)];
        U64 enemyPawns = pos.bb[makePiece(them, PAWN)];
        U64 safeMobMask = ~(pos.occ[us] | pawnAtt[them]);
        int enemyKingSq = pos.kingSq[them];
        int ownKingSq = pos.kingSq[us];

        // 1. Pawns: PeSTO + Doubled / Isolated / Backward / Passed (Protected, Connected, King Dist)
        U64 bbP = ownPawns;
        while (bbP) {
            int sq = popLsb(bbP);
            int pstIdx = (us == WHITE) ? (sq ^ 56) : sq;
            mg[us] += MG_VALUE[PAWN] + MG_PST[PAWN][pstIdx];
            eg[us] += EG_VALUE[PAWN] + EG_PST[PAWN][pstIdx];

            int f = fileOf(sq);
            int rr = relRank(us, sq);

            // Doubled pawn
            if (ownPawns & forwardFileMask[us][sq]) {
                mg[us] -= 12;
                eg[us] -= 20;
            }

            // Isolated pawn
            bool isolated = (ownPawns & adjFileMaskTbl[f]) == 0ULL;
            if (isolated) {
                mg[us] -= 14;
                eg[us] -= 18;
            } else {
                // Backward pawn: no friendly pawn behind or alongside on adjacent files, stop square controlled by enemy pawn
                int stopSq = (us == WHITE) ? (sq + 8) : (sq - 8);
                if ((ownPawns & backwardSpanMask[us][sq]) == 0ULL &&
                    ((1ULL << stopSq) & pawnAtt[them])) {
                    mg[us] -= 10;
                    eg[us] -= 14;
                }
            }

            // Passed pawn
            if ((enemyPawns & passedPawnMask[us][sq]) == 0ULL) {
                mg[us] += PASSED_MG[rr];
                eg[us] += PASSED_EG[rr];

                // Protected passed pawn
                if (pawnAtt[us] & (1ULL << sq)) {
                    mg[us] += 6 + rr * 2;
                    eg[us] += 10 + rr * 4;
                }

                // Connected passed pawn (friendly pawn on adjacent file on same or +-1 rank)
                U64 phalanxMask = adjFileMaskTbl[f] &
                    ((RANK_1 << (rankOf(sq) * 8)) |
                     (rankOf(sq) > 0 ? (RANK_1 << ((rankOf(sq) - 1) * 8)) : 0ULL) |
                     (rankOf(sq) < 7 ? (RANK_1 << ((rankOf(sq) + 1) * 8)) : 0ULL));
                if (ownPawns & phalanxMask) {
                    mg[us] += 10 + rr * 2;
                    eg[us] += 12 + rr * 4;
                }

                // Endgame king proximity to passed pawn stop square
                if (rr >= 3) {
                    int stopSq = (us == WHITE) ? (sq + 8) : (sq - 8);
                    int scale = rr - 2;
                    eg[us] += manhattanDist(enemyKingSq, stopSq) * 5 * scale;
                    eg[us] -= manhattanDist(ownKingSq, stopSq) * 2 * scale;
                }
            }
        }

        // 2. Knights: PeSTO + Safe Mobility + Outposts + King Zone Attacks
        U64 bbN = pos.bb[makePiece(us, KNIGHT)];
        while (bbN) {
            int sq = popLsb(bbN);
            phase += PHASE_WEIGHT[KNIGHT];
            int pstIdx = (us == WHITE) ? (sq ^ 56) : sq;
            mg[us] += MG_VALUE[KNIGHT] + MG_PST[KNIGHT][pstIdx];
            eg[us] += EG_VALUE[KNIGHT] + EG_PST[KNIGHT][pstIdx];

            U64 att = knightAttacksTbl[sq];
            int mob = popcount(att & safeMobMask);
            mg[us] += (mob - 4) * 4;
            eg[us] += (mob - 4) * 4;

            // Knight Outpost
            int rr = relRank(us, sq);
            int f = fileOf(sq);
            if (rr >= 3 && rr <= 5 && f >= 1 && f <= 6 &&
                (pawnAtt[us] & (1ULL << sq)) &&
                (enemyPawns & outpostMask[us][sq]) == 0ULL) {
                int central = (f >= 2 && f <= 5) ? 8 : 0;
                mg[us] += 25 + central;
                eg[us] += 18 + central / 2;
            }

            if (att & kingZone[them]) {
                ++kingAttackersCnt[them];
                kingAttackUnits[them] += 2;
            }
        }

        // 3. Bishops: PeSTO + Safe Mobility + Bishop Pair + King Zone Attacks
        U64 bbB = pos.bb[makePiece(us, BISHOP)];
        int bishopCount = 0;
        while (bbB) {
            ++bishopCount;
            int sq = popLsb(bbB);
            phase += PHASE_WEIGHT[BISHOP];
            int pstIdx = (us == WHITE) ? (sq ^ 56) : sq;
            mg[us] += MG_VALUE[BISHOP] + MG_PST[BISHOP][pstIdx];
            eg[us] += EG_VALUE[BISHOP] + EG_PST[BISHOP][pstIdx];

            U64 att = bishopAttacks(sq, pos.occ[2]);
            int mob = popcount(att & safeMobMask);
            mg[us] += (mob - 6) * 5;
            eg[us] += (mob - 6) * 5;

            if (att & kingZone[them]) {
                ++kingAttackersCnt[them];
                kingAttackUnits[them] += 2;
            }
        }
        if (bishopCount >= 2) {
            mg[us] += 30;
            eg[us] += 50;
        }

        // 4. Rooks: PeSTO + Safe Mobility + Open/Semi-Open Files + 7th Rank + King Zone Attacks
        U64 bbR = pos.bb[makePiece(us, ROOK)];
        while (bbR) {
            int sq = popLsb(bbR);
            phase += PHASE_WEIGHT[ROOK];
            int pstIdx = (us == WHITE) ? (sq ^ 56) : sq;
            mg[us] += MG_VALUE[ROOK] + MG_PST[ROOK][pstIdx];
            eg[us] += EG_VALUE[ROOK] + EG_PST[ROOK][pstIdx];

            U64 att = rookAttacks(sq, pos.occ[2]);
            int mob = popcount(att & safeMobMask);
            mg[us] += (mob - 7) * 3;
            eg[us] += (mob - 7) * 4;

            int f = fileOf(sq);
            if ((ownPawns & fileMaskTbl[f]) == 0ULL) {
                if ((enemyPawns & fileMaskTbl[f]) == 0ULL) {
                    mg[us] += 24;
                    eg[us] += 14;
                } else {
                    mg[us] += 12;
                    eg[us] += 8;
                }
            }

            if (relRank(us, sq) == 6 &&
                (relRank(us, enemyKingSq) == 7 || (enemyPawns & (us == WHITE ? RANK_7 : RANK_2)))) {
                mg[us] += 22;
                eg[us] += 35;
            }

            if (att & kingZone[them]) {
                ++kingAttackersCnt[them];
                kingAttackUnits[them] += 3;
            }
        }

        // 5. Queens: PeSTO + Safe Mobility + King Zone Attacks
        U64 bbQ = pos.bb[makePiece(us, QUEEN)];
        while (bbQ) {
            int sq = popLsb(bbQ);
            phase += PHASE_WEIGHT[QUEEN];
            int pstIdx = (us == WHITE) ? (sq ^ 56) : sq;
            mg[us] += MG_VALUE[QUEEN] + MG_PST[QUEEN][pstIdx];
            eg[us] += EG_VALUE[QUEEN] + EG_PST[QUEEN][pstIdx];

            U64 att = queenAttacks(sq, pos.occ[2]);
            int mob = popcount(att & safeMobMask);
            mg[us] += (mob - 14) * 2;
            eg[us] += (mob - 14) * 3;

            if (att & kingZone[them]) {
                ++kingAttackersCnt[them];
                kingAttackUnits[them] += 5;
            }
        }

        // 6. King PST + Pawn Shield + Open/Semi-Open Files near King
        {
            int kSq = ownKingSq;
            int pstIdx = (us == WHITE) ? (kSq ^ 56) : kSq;
            mg[us] += MG_PST[KING][pstIdx];
            eg[us] += EG_PST[KING][pstIdx];

            int kf = fileOf(kSq);
            int krr = relRank(us, kSq);
            int fLo = std::max(0, kf - 1);
            int fHi = std::min(7, kf + 1);

            bool enemyHasHeavy = (pos.bb[makePiece(them, QUEEN)] != 0ULL) ||
                                 (popcount(pos.bb[makePiece(them, ROOK)]) >= 2);
            if (enemyHasHeavy) {
                for (int f = fLo; f <= fHi; ++f) {
                    U64 ownOnFile = ownPawns & fileMaskTbl[f];
                    U64 enemyOnFile = enemyPawns & fileMaskTbl[f];

                    // Open & semi-open file penalties on king & adjacent files
                    if (!ownOnFile) {
                        if (!enemyOnFile) {
                            mg[us] -= (f == kf) ? 32 : 22;
                        } else {
                            mg[us] -= (f == kf) ? 20 : 14;
                        }
                    } else if (krr <= 1) {
                        // Pawn shield evaluation on 2nd & 3rd ranks ahead of king
                        int r2Sq = makeSq(f, us == WHITE ? 1 : 6);
                        int r3Sq = makeSq(f, us == WHITE ? 2 : 5);
                        if (ownOnFile & (1ULL << r2Sq)) {
                            mg[us] += 10; // intact shield on 2nd rank
                        } else if (ownOnFile & (1ULL << r3Sq)) {
                            mg[us] -= 8;  // pushed to 3rd rank
                        } else {
                            mg[us] -= 18; // pushed far ahead
                        }
                    }
                }
            }
        }
    }

    // 7. Quadratic King Zone Attack Danger
    for (int ci = 0; ci < 2; ++ci) {
        Color us = static_cast<Color>(ci);
        Color them = ~us;
        if (kingAttackUnits[us] > 0) {
            bool enemyHasQueen = (pos.bb[makePiece(them, QUEEN)] != 0ULL);
            int units = kingAttackUnits[us];
            int danger = 0;
            if (kingAttackersCnt[us] >= 2) {
                danger = std::min(500, (units * units * (enemyHasQueen ? 5 : 3)) / 3);
            } else {
                danger = units * (enemyHasQueen ? 5 : 2);
            }
            mg[us] -= danger;
        }
    }

    // 8. Mop-Up Evaluation for converting winning endgames cleanly
    int clampedPhase = std::min(phase, 24);
    if (clampedPhase <= 6) {
        int wNonPawn = popcount(pos.bb[W_KNIGHT]) * 320 + popcount(pos.bb[W_BISHOP]) * 330 +
                       popcount(pos.bb[W_ROOK]) * 500   + popcount(pos.bb[W_QUEEN]) * 900;
        int bNonPawn = popcount(pos.bb[B_KNIGHT]) * 320 + popcount(pos.bb[B_BISHOP]) * 330 +
                       popcount(pos.bb[B_ROOK]) * 500   + popcount(pos.bb[B_QUEEN]) * 900;
        int wMat = wNonPawn + popcount(pos.bb[W_PAWN]) * 100;
        int bMat = bNonPawn + popcount(pos.bb[B_PAWN]) * 100;

        if (wMat - bMat >= 300 && bNonPawn <= 350) {
            int mop = CENTER_DIST[pos.kingSq[BLACK]] * 12 +
                      (14 - manhattanDist(pos.kingSq[WHITE], pos.kingSq[BLACK])) * 5;
            eg[WHITE] += mop;
        } else if (bMat - wMat >= 300 && wNonPawn <= 350) {
            int mop = CENTER_DIST[pos.kingSq[WHITE]] * 12 +
                      (14 - manhattanDist(pos.kingSq[BLACK], pos.kingSq[WHITE])) * 5;
            eg[BLACK] += mop;
        }
    }

    int mgTotal = mg[WHITE] - mg[BLACK];
    int egTotal = eg[WHITE] - eg[BLACK];

    // Tempo Bonus
    int tempoMg = (pos.stm == WHITE) ? 12 : -12;
    int tempoEg = (pos.stm == WHITE) ? 8  : -8;
    mgTotal += tempoMg;
    egTotal += tempoEg;

    int whiteEval = (mgTotal * clampedPhase + egTotal * (24 - clampedPhase)) / 24;
    int stmEval = (pos.stm == WHITE) ? whiteEval : -whiteEval;

    return { mgTotal, egTotal, clampedPhase, whiteEval, stmEval };
}

static inline int evaluate(const Position& pos) {
    return evaluateDetailed(pos).stmEval;
}

// ============================================================================
// 10. 4-BUCKET CACHE-ALIGNED TRANSPOSITION TABLE (TT)
// ============================================================================

enum Bound : U8 {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

struct TTEntry {
    U32     key32;
    Move    move;
    int16_t score;
    int16_t eval;
    int8_t  depth;
    U8      genBound; // upper 6 bits: generation (0..63), lower 2 bits: Bound

    inline Bound bound() const { return static_cast<Bound>(genBound & 3U); }
    inline U8 generation() const { return static_cast<U8>(genBound >> 2); }
};

struct alignas(64) TTBucket {
    TTEntry entries[4];
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");
static_assert(sizeof(TTBucket) == 64, "TTBucket must align to 64-byte cache line");

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }

    void resize(std::size_t mb) {
        mb = std::clamp<std::size_t>(mb, 1, 2048);
        std::size_t bytes = mb * 1024ULL * 1024ULL;
        std::size_t count = std::max<std::size_t>(1, bytes / sizeof(TTBucket));
        buckets_.assign(count, TTBucket{});
        clear();
    }

    void clear() {
        std::memset(buckets_.data(), 0, buckets_.size() * sizeof(TTBucket));
        generation_ = 0;
    }

    void nextGeneration() {
        generation_ = static_cast<U8>((generation_ + 1) & 63U);
    }

    inline std::size_t indexOf(U64 key) const {
#ifdef __SIZEOF_INT128__
        return static_cast<std::size_t>(
            (static_cast<unsigned __int128>(key) * buckets_.size()) >> 64);
#else
        return static_cast<std::size_t>(key % buckets_.size());
#endif
    }

    bool probe(U64 key, TTEntry& out) const {
        const TTBucket& b = buckets_[indexOf(key)];
        U32 k32 = static_cast<U32>(key >> 32);
        for (int i = 0; i < 4; ++i) {
            if (b.entries[i].key32 == k32 && b.entries[i].bound() != BOUND_NONE) {
                out = b.entries[i];
                return true;
            }
        }
        return false;
    }

    void store(U64 key, Move move, int score, int staticEval, int depth, Bound bound) {
        TTBucket& b = buckets_[indexOf(key)];
        U32 k32 = static_cast<U32>(key >> 32);
        U8 gen = generation_;

        TTEntry* replace = &b.entries[0];
        int worstPriority = std::numeric_limits<int>::max();

        for (int i = 0; i < 4; ++i) {
            TTEntry& e = b.entries[i];
            // Exact key match -> update in place
            if (e.key32 == k32 && e.bound() != BOUND_NONE) {
                if (move == MOVE_NONE) move = e.move;
                if (bound == BOUND_EXACT || depth + 3 >= e.depth || e.generation() != gen) {
                    e.move = move;
                    e.score = static_cast<int16_t>(score);
                    e.eval = static_cast<int16_t>(staticEval);
                    e.depth = static_cast<int8_t>(depth);
                    e.genBound = static_cast<U8>((gen << 2) | static_cast<U8>(bound));
                } else {
                    e.move = move; // Always refresh move if present
                }
                return;
            }

            if (e.bound() == BOUND_NONE) {
                replace = &e;
                break;
            }

            int age = static_cast<int>((gen - e.generation()) & 63U);
            int priority = static_cast<int>(e.depth) - 8 * age;
            if (priority < worstPriority) {
                worstPriority = priority;
                replace = &e;
            }
        }

        replace->key32 = k32;
        replace->move = move;
        replace->score = static_cast<int16_t>(score);
        replace->eval = static_cast<int16_t>(staticEval);
        replace->depth = static_cast<int8_t>(depth);
        replace->genBound = static_cast<U8>((gen << 2) | static_cast<U8>(bound));
    }

    int hashfull() const {
        std::size_t sampleBuckets = std::min<std::size_t>(1000, buckets_.size());
        int used = 0;
        for (std::size_t i = 0; i < sampleBuckets; ++i) {
            for (int j = 0; j < 4; ++j) {
                const TTEntry& e = buckets_[i].entries[j];
                if (e.bound() != BOUND_NONE && e.generation() == generation_) ++used;
            }
        }
        return static_cast<int>((used * 1000ULL) / (sampleBuckets * 4ULL));
    }

private:
    std::vector<TTBucket> buckets_;
    U8 generation_ = 0;
};

static inline int scoreToTT(int score, int ply) {
    if (score > SCORE_MATE_IN_MAX) return score + ply;
    if (score < -SCORE_MATE_IN_MAX) return score - ply;
    return score;
}

static inline int scoreFromTT(int score, int ply) {
    if (score > SCORE_MATE_IN_MAX) return score - ply;
    if (score < -SCORE_MATE_IN_MAX) return score + ply;
    return score;
}

// ============================================================================
// 11. SEARCH ENGINE (PVS, ASPIRATION, QSEARCH, ORDERING, PRUNING, LMR)
// ============================================================================

static int lmrTable[64][64];

static void initLMR() {
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d == 0 || m == 0) {
                lmrTable[d][m] = 0;
            } else {
                double r = 0.75 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 2.25;
                lmrTable[d][m] = static_cast<int>(r);
            }
        }
    }
}

struct SearchLimits {
    int  wtime     = -1;
    int  btime     = -1;
    int  winc      = 0;
    int  binc      = 0;
    int  movesToGo = 0;
    int  moveTime  = -1;
    int  maxDepth  = MAX_PLY - 4;
    U64  maxNodes  = 0;
    bool infinite  = false;
    bool ponder    = false;
};

class Engine {
public:
    TranspositionTable tt;
    Position rootPos;
    std::vector<U64> gameKeys;

    bool chess960 = false;
    int  moveOverhead = 50;

    std::atomic<bool> stopped{false};
    std::atomic<bool> ponderMode{false};
    std::thread searchThread;

    Engine() {
        rootPos.setFEN(STARTPOS_FEN);
        gameKeys.push_back(rootPos.key);
        clearHeuristics();
    }

    ~Engine() {
        stopSearch();
    }

    void clearHeuristics() {
        std::memset(killers_, 0, sizeof(killers_));
        std::memset(countermoves_, 0, sizeof(countermoves_));
        std::memset(history_, 0, sizeof(history_));
    }

    void newGame() {
        stopSearch();
        tt.clear();
        clearHeuristics();
        rootPos.setFEN(STARTPOS_FEN);
        gameKeys.clear();
        gameKeys.push_back(rootPos.key);
    }

    void stopSearch() {
        stopped.store(true, std::memory_order_relaxed);
        ponderMode.store(false, std::memory_order_relaxed);
        if (searchThread.joinable()) searchThread.join();
    }

    void ponderHit() {
        if (ponderMode.load(std::memory_order_relaxed)) {
            startTimeMs_.store(nowMs(), std::memory_order_relaxed);
            ponderMode.store(false, std::memory_order_relaxed);
        }
    }

    void startSearch(const SearchLimits& lim) {
        stopSearch();
        stopped.store(false, std::memory_order_relaxed);
        ponderMode.store(lim.ponder, std::memory_order_relaxed);

        Position posCopy = rootPos;
        std::vector<U64> keysCopy = gameKeys;
        SearchLimits limCopy = lim;

        searchThread = std::thread([this, posCopy, keysCopy, limCopy]() mutable {
            this->searchWorker(posCopy, keysCopy, limCopy);
        });
    }

private:
    // Search state & heuristics
    U64  nodes_ = 0;
    int  selDepth_ = 0;
    bool useTimeLimit_ = false;
    bool allowTimeAbort_ = false;
    U64  softLimitMs_ = 0;
    U64  hardLimitMs_ = 0;
    U64  maxNodesLimit_ = 0;
    bool infiniteMode_ = false;
    std::atomic<U64> startTimeMs_{0};

    Move pvTable_[MAX_PLY][MAX_PLY];
    int  pvLength_[MAX_PLY];
    Move killers_[MAX_PLY][2];
    Move countermoves_[64][64];
    int  history_[2][64][64];
    Move moveStack_[MAX_PLY + 4];
    U64  pathKeys_[MAX_PLY + 4];

    const std::vector<U64>* activeGameKeys_ = nullptr;

    inline void updateHistory(int& h, int bonus) {
        int clamped = std::clamp(bonus, -1024, 1024);
        h += clamped - (h * std::abs(clamped)) / 1024;
    }

    inline void checkTime() {
        if (stopped.load(std::memory_order_relaxed)) return;
        if (maxNodesLimit_ > 0 && nodes_ >= maxNodesLimit_) {
            stopped.store(true, std::memory_order_relaxed);
            return;
        }
        if (allowTimeAbort_ && useTimeLimit_ && !infiniteMode_ && !ponderMode.load(std::memory_order_relaxed)) {
            U64 elapsed = nowMs() - startTimeMs_.load(std::memory_order_relaxed);
            if (elapsed >= hardLimitMs_) {
                stopped.store(true, std::memory_order_relaxed);
            }
        }
    }

    bool isDraw(const Position& pos, int ply) const {
        if (pos.isInsufficientMaterial()) return true;

        // 50-move rule (checkmate at halfMoveClock == 100 takes precedence)
        if (pos.halfMoveClock >= 100) {
            if (!pos.inCheck(pos.stm)) return true;
            MoveList list;
            generateMoves(pos, list, false);
            Position tmp = pos;
            StateInfo st;
            for (int i = 0; i < list.count; ++i) {
                if (tmp.makeMove(list.moves[i], st)) {
                    tmp.unmakeMove(list.moves[i], st);
                    return true; // Has legal move -> not checkmate -> 50-move draw
                }
            }
            return false; // Checkmate
        }

        // Repetition check across both current search path (pathKeys_) and game history (gameKeys)
        U64 curKey = pos.key;
        int maxLookback = pos.halfMoveClock;
        int searchHits = 0;

        for (int p = ply - 2; p >= 0 && (ply - p) <= maxLookback; p -= 2) {
            if (pathKeys_[p] == curKey) {
                ++searchHits;
                if (searchHits >= 1) return true; // 2-fold repetition within search tree
            }
        }

        if (activeGameKeys_ && activeGameKeys_->size() > 1) {
            int gameHits = 0;
            int gSize = static_cast<int>(activeGameKeys_->size());
            // activeGameKeys_->back() corresponds to pathKeys_[0] (root)
            for (int i = gSize - 1 - ((ply & 1) ? 1 : 2); i >= 0; i -= 2) {
                int dist = ply + (gSize - 1 - i);
                if (dist > maxLookback) break;
                if ((*activeGameKeys_)[static_cast<std::size_t>(i)] == curKey) {
                    ++gameHits;
                    if (gameHits >= 2) return true; // 3-fold repetition
                    if (ply > 0 && gameHits >= 1) return true; // Avoid repeating an already played position
                }
            }
        }

        return false;
    }

    void scoreMoves(const Position& pos, const MoveList& list, int* scores,
                    Move ttMove, int ply, Move prevMove) const {
        static constexpr int MVV_VAL[7] = { 100, 320, 330, 500, 900, 10000, 0 };
        Color us = pos.stm;
        Move counter = (prevMove != MOVE_NONE)
                           ? countermoves_[moveFrom(prevMove)][moveTo(prevMove)]
                           : MOVE_NONE;

        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];

            // 1. TT Move
            if (m == ttMove) {
                scores[i] = 2000000;
                continue;
            }

            bool cap = isCapture(m);
            bool promo = isPromotion(m);

            // 2. Winning & equal captures (SEE >= 0) vs 7. Losing captures (SEE < 0)
            if (cap) {
                int seeScore = see(pos, m);
                int victimPt = (moveFlag(m) == FLAG_EP) ? PAWN : static_cast<int>(typeOf(pos.board[moveTo(m)]));
                int attackerPt = static_cast<int>(typeOf(pos.board[moveFrom(m)]));
                int mvvLva = MVV_VAL[victimPt] * 10 - attackerPt;
                if (promo) mvvLva += MVV_VAL[promoType(m)] * 8;

                if (seeScore >= 0) {
                    scores[i] = 1000000 + mvvLva + seeScore;
                } else {
                    scores[i] = -1000000 + seeScore;
                }
                continue;
            }

            // 3. Quiet Pawn Promotions (Q -> N -> R -> B)
            if (promo) {
                PieceType pt = promoType(m);
                if (pt == QUEEN)       scores[i] = 950000;
                else if (pt == KNIGHT) scores[i] = 940000;
                else if (pt == ROOK)   scores[i] = 930000;
                else                   scores[i] = 920000;
                continue;
            }

            // 4. Killer Moves (2 slots per ply)
            if (m == killers_[ply][0]) {
                scores[i] = 900000;
                continue;
            }
            if (m == killers_[ply][1]) {
                scores[i] = 890000;
                continue;
            }

            // 5. Countermove Heuristic
            if (m == counter) {
                scores[i] = 880000;
                continue;
            }

            // 6. History Heuristic
            scores[i] = 100000 + history_[us][moveFrom(m)][moveTo(m)];
        }
    }

    static inline Move pickMove(MoveList& list, int* scores, int startIdx) {
        int bestIdx = startIdx;
        int bestScore = scores[startIdx];
        for (int i = startIdx + 1; i < list.count; ++i) {
            if (scores[i] > bestScore) {
                bestScore = scores[i];
                bestIdx = i;
            }
        }
        if (bestIdx != startIdx) {
            std::swap(list.moves[startIdx], list.moves[bestIdx]);
            std::swap(scores[startIdx], scores[bestIdx]);
        }
        return list.moves[startIdx];
    }

    int qsearch(Position& pos, int alpha, int beta, int ply) {
        if ((nodes_ & 1023ULL) == 0) checkTime();
        if (stopped.load(std::memory_order_relaxed)) return 0;

        ++nodes_;
        if (ply > selDepth_) selDepth_ = ply;

        if (ply > 0 && isDraw(pos, ply)) return 0;
        if (ply >= MAX_PLY - 1) return evaluate(pos);

        bool isPV = (beta - alpha > 1);
        bool inCheck = pos.inCheck(pos.stm);

        // TT probe in Quiescence Search
        TTEntry tte{};
        Move ttMove = MOVE_NONE;
        bool ttHit = tt.probe(pos.key, tte);
        if (ttHit) {
            ttMove = tte.move;
            int ttScore = scoreFromTT(tte.score, ply);
            if (!isPV) {
                Bound b = tte.bound();
                if (b == BOUND_EXACT ||
                    (b == BOUND_LOWER && ttScore >= beta) ||
                    (b == BOUND_UPPER && ttScore <= alpha)) {
                    return ttScore;
                }
            }
        }

        int origAlpha = alpha;
        int standPat = -SCORE_INF;

        if (!inCheck) {
            standPat = (ttHit && tte.eval != SCORE_NONE) ? static_cast<int>(tte.eval) : evaluate(pos);
            if (standPat >= beta) return standPat;
            if (standPat > alpha) alpha = standPat;

            // Big Delta Pruning (disabled if side to move has a pawn ready to promote)
            U64 seventhRank = (pos.stm == WHITE) ? RANK_7 : RANK_2;
            bool hasPromoPawn = (pos.bb[makePiece(pos.stm, PAWN)] & seventhRank) != 0ULL;
            if (!hasPromoPawn && standPat + 975 < alpha) return alpha;
        }

        MoveList list;
        generateMoves(pos, list, !inCheck); // All evasions when in check; captures & promotions otherwise

        int scores[MAX_MOVES];
        scoreMoves(pos, list, scores, ttMove, ply, MOVE_NONE);

        int bestScore = inCheck ? -SCORE_INF : standPat;
        Move bestMove = MOVE_NONE;
        int legalMoves = 0;
        StateInfo st;

        for (int i = 0; i < list.count; ++i) {
            Move m = pickMove(list, scores, i);

            if (!inCheck) {
                bool promo = isPromotion(m);
                // Per-move Delta Pruning
                if (!promo) {
                    PieceType capPt = (moveFlag(m) == FLAG_EP) ? PAWN : typeOf(pos.board[moveTo(m)]);
                    if (standPat + SEE_VAL[capPt] + 200 < alpha) continue;
                }
                // Drop losing captures via SEE (including TT capture move)
                if (!promo && (scores[i] < 0 || (m == ttMove && see(pos, m) < 0))) continue;
                if (promo && isCapture(m) && see(pos, m) < 0) continue;
            }

            if (!pos.makeMove(m, st)) continue;
            ++legalMoves;
            pathKeys_[ply + 1] = pos.key;

            int score = -qsearch(pos, -beta, -alpha, ply + 1);
            pos.unmakeMove(m, st);

            if (stopped.load(std::memory_order_relaxed)) return 0;

            if (score > bestScore) {
                bestScore = score;
                bestMove = m;
                if (score > alpha) {
                    alpha = score;
                    if (score >= beta) break;
                }
            }
        }

        if (inCheck && legalMoves == 0) {
            return -SCORE_MATE + ply;
        }

        Bound b = (bestScore >= beta) ? BOUND_LOWER
                                      : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        tt.store(pos.key, bestMove, scoreToTT(bestScore, ply),
                 inCheck ? SCORE_NONE : standPat, 0, b);

        return bestScore;
    }

    int negamax(Position& pos, int alpha, int beta, int depth, int ply, bool allowNull) {
        pvLength_[ply] = ply;
        if ((nodes_ & 1023ULL) == 0) checkTime();
        if (stopped.load(std::memory_order_relaxed)) return 0;

        bool isRoot = (ply == 0);
        bool isPV = (beta - alpha > 1);

        if (!isRoot) {
            if (isDraw(pos, ply)) return 0;
            // Mate distance pruning
            alpha = std::max(alpha, -SCORE_MATE + ply);
            beta = std::min(beta, SCORE_MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        bool inCheck = pos.inCheck(pos.stm);

        // Check Extension
        if (inCheck && ply < MAX_PLY - 2) {
            ++depth;
        }

        if (depth <= 0) {
            return qsearch(pos, alpha, beta, ply);
        }

        ++nodes_;
        if (ply > selDepth_) selDepth_ = ply;

        if (ply >= MAX_PLY - 1) {
            return evaluate(pos);
        }

        int origAlpha = alpha;

        // 1. Transposition Table Probe
        TTEntry tte{};
        Move ttMove = MOVE_NONE;
        bool ttHit = tt.probe(pos.key, tte);
        if (ttHit) {
            ttMove = tte.move;
            int ttScore = scoreFromTT(tte.score, ply);
            if (!isPV && tte.depth >= depth) {
                Bound b = tte.bound();
                if (b == BOUND_EXACT ||
                    (b == BOUND_LOWER && ttScore >= beta) ||
                    (b == BOUND_UPPER && ttScore <= alpha)) {
                    return ttScore;
                }
            }
        }

        // 2. Internal Iterative Reductions (IIR)
        if (depth >= 4 && ttMove == MOVE_NONE && !inCheck) {
            --depth;
        }

        // 3. Static Evaluation
        int staticEval = SCORE_NONE;
        if (!inCheck) {
            staticEval = (ttHit && tte.eval != SCORE_NONE) ? static_cast<int>(tte.eval) : evaluate(pos);
        }

        // 4. Pre-Move Pruning (non-PV, not in check, non-mate bounds)
        if (!isPV && !inCheck && std::abs(beta) < SCORE_MATE_IN_MAX) {
            // Reverse Futility Pruning (Static Null Move Pruning)
            if (depth <= 7 && staticEval - 80 * depth >= beta) {
                return staticEval;
            }

            // Razoring
            if (depth <= 2 && staticEval + 300 * depth <= alpha) {
                int qScore = qsearch(pos, alpha, beta, ply);
                if (qScore <= alpha) return qScore;
            }

            // Null Move Pruning (NMP) with zugzwang guard & adaptive reduction
            if (allowNull && depth >= 3 && staticEval >= beta && pos.hasNonPawnMaterial(pos.stm)) {
                int R = 3 + depth / 6 + std::min(3, (staticEval - beta) / 200);
                StateInfo st;
                pos.makeNullMove(st);
                moveStack_[ply] = MOVE_NONE;
                pathKeys_[ply + 1] = pos.key;
                int nullScore = -negamax(pos, -beta, -beta + 1, depth - 1 - R, ply + 1, false);
                pos.unmakeNullMove(st);

                if (stopped.load(std::memory_order_relaxed)) return 0;
                if (nullScore >= beta) {
                    return (nullScore >= SCORE_MATE_IN_MAX) ? beta : nullScore;
                }
            }
        }

        // 5. Generate & Score Moves
        MoveList list;
        generateMoves(pos, list, false);
        int scores[MAX_MOVES];
        Move prevMove = (ply > 0) ? moveStack_[ply - 1] : MOVE_NONE;
        Move counterMove = (prevMove != MOVE_NONE)
                               ? countermoves_[moveFrom(prevMove)][moveTo(prevMove)]
                               : MOVE_NONE;
        scoreMoves(pos, list, scores, ttMove, ply, prevMove);

        int bestScore = -SCORE_INF;
        Move bestMove = MOVE_NONE;
        int legalMoves = 0;
        int quietsTried = 0;
        Move quietsList[MAX_MOVES];
        StateInfo st;
        Color us = pos.stm;

        for (int i = 0; i < list.count; ++i) {
            Move m = pickMove(list, scores, i);
            bool cap = isCapture(m);
            bool promo = isPromotion(m);
            bool quiet = !cap && !promo;

            // Late Move Pruning (LMP) before makeMove
            if (!isRoot && !isPV && !inCheck && quiet &&
                legalMoves > 0 && bestScore > -SCORE_MATE_IN_MAX &&
                depth <= 6 && quietsTried >= 3 + depth * depth) {
                continue;
            }

            if (!pos.makeMove(m, st)) continue;
            ++legalMoves;
            bool givesCheck = pos.inCheck(pos.stm);

            // Futility Pruning for late quiet non-checking moves
            if (!isRoot && !isPV && !inCheck && !givesCheck && quiet &&
                legalMoves > 1 && bestScore > -SCORE_MATE_IN_MAX &&
                depth <= 6 && staticEval + 100 * depth + 100 <= alpha) {
                pos.unmakeMove(m, st);
                continue;
            }

            moveStack_[ply] = m;
            pathKeys_[ply + 1] = pos.key;

            int score;
            if (legalMoves == 1) {
                score = -negamax(pos, -beta, -alpha, depth - 1, ply + 1, true);
            } else {
                // Late Move Reductions (LMR)
                int R = 0;
                if (depth >= 3 && legalMoves >= 3 && quiet && !inCheck) {
                    R = lmrTable[std::min(depth, 63)][std::min(legalMoves, 63)];
                    if (isPV) --R;
                    if (givesCheck) --R;
                    if (m == killers_[ply][0] || m == killers_[ply][1] || m == counterMove) --R;
                    R -= history_[us][moveFrom(m)][moveTo(m)] / 512;
                    R = std::clamp(R, 0, depth - 2);
                }

                // PVS zero-window search with reduction
                score = -negamax(pos, -alpha - 1, -alpha, depth - 1 - R, ply + 1, true);

                // Re-search at full depth if reduced search beat alpha
                if (R > 0 && score > alpha) {
                    score = -negamax(pos, -alpha - 1, -alpha, depth - 1, ply + 1, true);
                }

                // Re-search with full window in PV nodes
                if (score > alpha && score < beta) {
                    score = -negamax(pos, -beta, -alpha, depth - 1, ply + 1, true);
                }
            }

            pos.unmakeMove(m, st);

            if (stopped.load(std::memory_order_relaxed)) return 0;

            if (quiet && quietsTried < MAX_MOVES) {
                quietsList[quietsTried++] = m;
            }

            if (score > bestScore) {
                bestScore = score;
                bestMove = m;

                if (score > alpha) {
                    alpha = score;

                    // Update PV table
                    pvTable_[ply][ply] = m;
                    int nextLen = pvLength_[ply + 1];
                    for (int nextPly = ply + 1; nextPly < nextLen; ++nextPly) {
                        pvTable_[ply][nextPly] = pvTable_[ply + 1][nextPly];
                    }
                    pvLength_[ply] = nextLen;

                    if (score >= beta) {
                        // Update quiet move ordering heuristics on beta cutoff
                        if (quiet) {
                            if (m != killers_[ply][0]) {
                                killers_[ply][1] = killers_[ply][0];
                                killers_[ply][0] = m;
                            }
                            if (prevMove != MOVE_NONE) {
                                countermoves_[moveFrom(prevMove)][moveTo(prevMove)] = m;
                            }
                            int bonus = depth * depth;
                            updateHistory(history_[us][moveFrom(m)][moveTo(m)], bonus);
                            for (int q = 0; q < quietsTried - 1; ++q) {
                                Move qm = quietsList[q];
                                updateHistory(history_[us][moveFrom(qm)][moveTo(qm)], -bonus);
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (legalMoves == 0) {
            return inCheck ? (-SCORE_MATE + ply) : 0;
        }

        Bound b = (bestScore >= beta) ? BOUND_LOWER
                                      : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        tt.store(pos.key, bestMove, scoreToTT(bestScore, ply), staticEval, depth, b);

        return bestScore;
    }

    void allocateTime(const Position& pos, const SearchLimits& lim) {
        useTimeLimit_ = false;
        softLimitMs_ = 0;
        hardLimitMs_ = 0;
        maxNodesLimit_ = lim.maxNodes;
        infiniteMode_ = lim.infinite;

        if (lim.infinite) return;

        if (lim.moveTime > 0) {
            useTimeLimit_ = true;
            U64 mt = static_cast<U64>(std::max(1, lim.moveTime - moveOverhead));
            softLimitMs_ = mt;
            hardLimitMs_ = mt;
            return;
        }

        int timeLeft = (pos.stm == WHITE) ? lim.wtime : lim.btime;
        int inc      = (pos.stm == WHITE) ? lim.winc  : lim.binc;
        if (timeLeft > 0) {
            useTimeLimit_ = true;
            int usable = std::max(1, timeLeft - moveOverhead);
            int soft = 1, hard = 1;

            if (lim.movesToGo > 0) {
                int mtg = std::max(1, lim.movesToGo);
                int base = usable / mtg + (inc * 3) / 4;
                soft = std::min((usable * 4) / 5, (base * 85) / 100);
                hard = std::min((usable * 4) / 5, (base * 220) / 100);
            } else {
                // Adaptive sudden-death / increment allocation (bullet 1+0, 1+1, blitz, rapid)
                int estMtg = std::max(18, 36 - pos.fullMoveNumber / 3);
                int base = usable / estMtg + (inc * 3) / 4;
                soft = std::min(usable / 3, (base * 75) / 100);
                hard = std::min((usable * 2) / 3, (base * 280) / 100);
            }

            soft = std::max(1, soft);
            hard = std::max(soft, std::min(usable, hard));
            softLimitMs_ = static_cast<U64>(soft);
            hardLimitMs_ = static_cast<U64>(hard);
        }
    }

    void searchWorker(Position& pos, const std::vector<U64>& gKeys, const SearchLimits& lim) {
        activeGameKeys_ = &gKeys;
        tt.nextGeneration();
        nodes_ = 0;
        startTimeMs_.store(nowMs(), std::memory_order_relaxed);
        allocateTime(pos, lim);

        // Age history table slightly between moves instead of wiping
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history_[c][f][t] /= 2;
        std::memset(killers_, 0, sizeof(killers_));

        pathKeys_[0] = pos.key;
        moveStack_[0] = MOVE_NONE;

        // Guarantee at least one legal fallback move
        Move bestMove = MOVE_NONE;
        {
            MoveList rootList;
            generateMoves(pos, rootList, false);
            StateInfo st;
            for (int i = 0; i < rootList.count; ++i) {
                if (pos.makeMove(rootList.moves[i], st)) {
                    bestMove = rootList.moves[i];
                    pos.unmakeMove(rootList.moves[i], st);
                    break;
                }
            }
        }

        if (bestMove == MOVE_NONE) {
            std::cout << "bestmove 0000\n" << std::flush;
            return;
        }

        int prevScore = 0;
        int bestMoveStability = 0;
        Move prevBestMove = MOVE_NONE;
        Move ponderMove = MOVE_NONE;
        int maxDepth = std::clamp(lim.maxDepth, 1, MAX_PLY - 4);

        for (int depth = 1; depth <= maxDepth; ++depth) {
            allowTimeAbort_ = (depth > 1);
            selDepth_ = depth;
            int score = 0;

            // Aspiration Windows from depth >= 4
            if (depth < 4 || std::abs(prevScore) > 2500) {
                score = negamax(pos, -SCORE_INF, SCORE_INF, depth, 0, true);
            } else {
                int delta = 20;
                int alpha = std::max(-SCORE_INF, prevScore - delta);
                int beta  = std::min(SCORE_INF, prevScore + delta);

                for (;;) {
                    score = negamax(pos, alpha, beta, depth, 0, true);
                    if (stopped.load(std::memory_order_relaxed)) break;

                    if (score <= alpha) {
                        beta = (alpha + beta) / 2;
                        alpha = std::max(-SCORE_INF, score - delta);
                        delta *= 2;
                    } else if (score >= beta) {
                        beta = std::min(SCORE_INF, score + delta);
                        delta *= 2;
                    } else {
                        break;
                    }

                    if (delta > 1000) {
                        alpha = -SCORE_INF;
                        beta = SCORE_INF;
                    }
                }
            }

            if (stopped.load(std::memory_order_relaxed) && depth > 1) {
                break;
            }

            if (pvLength_[0] > 0 && pvTable_[0][0] != MOVE_NONE) {
                bestMove = pvTable_[0][0];
                ponderMove = (pvLength_[0] > 1) ? pvTable_[0][1] : MOVE_NONE;
            }

            // Track best move stability for adaptive time management
            if (bestMove == prevBestMove) {
                ++bestMoveStability;
            } else {
                bestMoveStability = 0;
                prevBestMove = bestMove;
            }

            U64 elapsed = std::max<U64>(1ULL, nowMs() - startTimeMs_.load(std::memory_order_relaxed));
            U64 nps = (nodes_ * 1000ULL) / elapsed;

            std::cout << "info depth " << depth
                      << " seldepth " << selDepth_
                      << " score ";
            if (score > SCORE_MATE_IN_MAX) {
                std::cout << "mate " << ((SCORE_MATE - score + 1) / 2);
            } else if (score < -SCORE_MATE_IN_MAX) {
                std::cout << "mate " << (-(SCORE_MATE + score) / 2);
            } else {
                std::cout << "cp " << score;
            }
            std::cout << " nodes " << nodes_
                      << " nps " << nps
                      << " hashfull " << tt.hashfull()
                      << " time " << elapsed
                      << " pv";
            for (int i = 0; i < pvLength_[0]; ++i) {
                std::cout << ' ' << moveToUCI(pvTable_[0][i], chess960);
            }
            std::cout << "\n" << std::flush;

            // Adaptive soft-limit time decision
            if (useTimeLimit_ && !infiniteMode_ && !ponderMode.load(std::memory_order_relaxed)) {
                U64 effSoft = softLimitMs_;
                if (depth >= 5 && bestMoveStability >= 4 && std::abs(score - prevScore) < 25) {
                    // Stable best move & score: conserve 35% time
                    effSoft = (softLimitMs_ * 65ULL) / 100ULL;
                } else if (depth >= 4 && (bestMoveStability == 0 || score < prevScore - 35)) {
                    // Best move changed or score dropped sharply: extend up to hard limit
                    effSoft = std::min<U64>(hardLimitMs_, (softLimitMs_ * 175ULL) / 100ULL);
                }
                if (elapsed >= effSoft) {
                    break;
                }
            }

            prevScore = score;
        }

        // UCI spec: in infinite or ponder mode, wait for stop/ponderhit before printing bestmove
        while ((infiniteMode_ || ponderMode.load(std::memory_order_relaxed)) &&
               !stopped.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::cout << "bestmove " << moveToUCI(bestMove, chess960);
        if (ponderMove != MOVE_NONE) {
            std::cout << " ponder " << moveToUCI(ponderMove, chess960);
        }
        std::cout << "\n" << std::flush;
    }
};

// ============================================================================
// 12. UCI PROTOCOL INTERFACE & DEBUG COMMANDS
// ============================================================================

static std::string toLowerTrim(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    std::string out = s.substr(a, b - a);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

static void handlePosition(Engine& engine, std::istringstream& iss) {
    engine.stopSearch();
    std::string token;
    if (!(iss >> token)) return;

    if (token == "startpos") {
        engine.rootPos.setFEN(STARTPOS_FEN);
        iss >> token; // possibly "moves"
    } else if (token == "fen") {
        std::string fen;
        while (iss >> token && token != "moves") {
            if (!fen.empty()) fen.push_back(' ');
            fen += token;
        }
        engine.rootPos.setFEN(fen);
    }

    engine.gameKeys.clear();
    engine.gameKeys.push_back(engine.rootPos.key);

    if (token == "moves") {
        std::string mStr;
        StateInfo st;
        while (iss >> mStr) {
            Move m = parseUCIMove(engine.rootPos, mStr, engine.chess960);
            if (m != MOVE_NONE && engine.rootPos.makeMove(m, st)) {
                engine.gameKeys.push_back(engine.rootPos.key);
            }
        }
    }
}

static void handleSetOption(Engine& engine, std::istringstream& iss) {
    engine.stopSearch();
    std::string token, name, value;
    bool readingName = false, readingValue = false;

    while (iss >> token) {
        std::string low = toLowerTrim(token);
        if (low == "name") {
            readingName = true;
            readingValue = false;
            continue;
        }
        if (low == "value") {
            readingName = false;
            readingValue = true;
            continue;
        }
        if (readingName) {
            if (!name.empty()) name.push_back(' ');
            name += token;
        } else if (readingValue) {
            if (!value.empty()) value.push_back(' ');
            value += token;
        }
    }

    std::string optName = toLowerTrim(name);
    std::string optVal  = toLowerTrim(value);

    if (optName == "hash") {
        try {
            int mb = std::stoi(optVal);
            engine.tt.resize(static_cast<std::size_t>(std::clamp(mb, 1, 2048)));
        } catch (...) {}
    } else if (optName == "move overhead") {
        try {
            int ov = std::stoi(optVal);
            engine.moveOverhead = std::clamp(ov, 0, 5000);
        } catch (...) {}
    } else if (optName == "uci_chess960") {
        engine.chess960 = (optVal == "true" || optVal == "1");
    } else if (optName == "clear hash") {
        engine.tt.clear();
        engine.clearHeuristics();
    }
}

static void handleGo(Engine& engine, std::istringstream& iss) {
    SearchLimits lim;
    std::string token;
    while (iss >> token) {
        if (token == "perft") {
            int depth = 1;
            iss >> depth;
            engine.stopSearch();
            Position pCopy = engine.rootPos;
            runPerft(pCopy, std::max(0, depth), true, engine.chess960);
            return;
        } else if (token == "wtime")     { iss >> lim.wtime; }
        else if (token == "btime")       { iss >> lim.btime; }
        else if (token == "winc")        { iss >> lim.winc; }
        else if (token == "binc")        { iss >> lim.binc; }
        else if (token == "movestogo")   { iss >> lim.movesToGo; }
        else if (token == "movetime")    { iss >> lim.moveTime; }
        else if (token == "depth")       { iss >> lim.maxDepth; }
        else if (token == "nodes")       { iss >> lim.maxNodes; }
        else if (token == "infinite")    { lim.infinite = true; }
        else if (token == "ponder")      { lim.ponder = true; }
    }
    engine.startSearch(lim);
}

static void uciLoop() {
    Engine engine;
    std::string line;

    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "uci") {
            std::cout << "id name Aegis 2.0\n"
                      << "id author Aegis Project\n"
                      << "option name Hash type spin default 64 min 1 max 2048\n"
                      << "option name Move Overhead type spin default 50 min 0 max 5000\n"
                      << "option name UCI_Chess960 type check default false\n"
                      << "option name Clear Hash type button\n"
                      << "uciok\n" << std::flush;
        } else if (cmd == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (cmd == "ucinewgame") {
            engine.newGame();
        } else if (cmd == "position") {
            handlePosition(engine, iss);
        } else if (cmd == "setoption") {
            handleSetOption(engine, iss);
        } else if (cmd == "go") {
            handleGo(engine, iss);
        } else if (cmd == "stop") {
            engine.stopSearch();
        } else if (cmd == "ponderhit") {
            engine.ponderHit();
        } else if (cmd == "quit") {
            engine.stopSearch();
            break;
        } else if (cmd == "d") {
            engine.rootPos.printBoard(engine.chess960);
        } else if (cmd == "eval") {
            EvalBreakdown eb = evaluateDetailed(engine.rootPos);
            std::cout << "Static Eval (STM):   " << eb.stmEval << " cp\n"
                      << "Static Eval (White): " << eb.whiteEval << " cp\n"
                      << "Midgame (White):     " << eb.mgScore << " cp\n"
                      << "Endgame (White):     " << eb.egScore << " cp\n"
                      << "Game Phase:          " << eb.phase << " / 24\n" << std::flush;
        } else if (cmd == "perft") {
            int depth = 1;
            iss >> depth;
            engine.stopSearch();
            Position pCopy = engine.rootPos;
            runPerft(pCopy, std::max(0, depth), false, engine.chess960);
        } else if (cmd == "divide") {
            int depth = 1;
            iss >> depth;
            engine.stopSearch();
            Position pCopy = engine.rootPos;
            runPerft(pCopy, std::max(0, depth), true, engine.chess960);
        }
    }
}

static void initAll() {
    initLeaperAttacks();
    initMagicForType(false); // Rooks
    initMagicForType(true);  // Bishops
    initZobrist();
    initEvalTables();
    initLMR();
}

} // namespace Aegis

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Aegis::initAll();
    Aegis::uciLoop();
    return 0;
}
