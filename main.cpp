// Aegis 1.0 - a self-contained UCI chess engine (C++17, STL only)
// Compile: g++ -O3 -std=c++17 main.cpp -o my_engine
//
// Features: bitboard move generation, full rules, Zobrist hashing,
// tapered evaluation, alpha-beta/PVS, quiescence, TT, killers/history,
// iterative deepening, UCI with asynchronous stop, perft.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using U64 = std::uint64_t;

// -----------------------------------------------------------------------------
// Basic types
// -----------------------------------------------------------------------------
enum Color { WHITE = 0, BLACK = 1 };
enum PieceType { NO_TYPE = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6 };

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;
constexpr int INF = 32000;
constexpr int MATE = 30000;
constexpr int MATE_THRESHOLD = MATE - 1000;

constexpr U64 BIT(int sq) { return 1ULL << sq; }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int fileOf(int sq) { return sq & 7; }
inline int rankOf(int sq) { return sq >> 3; }
inline int makePiece(int c, int t) { return (c << 3) | t; }
inline int colorOf(int pc) { return pc >> 3; }
inline int typeOf(int pc) { return pc & 7; }

// Move encoding: from[0..5] to[6..11] promo[12..14] flags[15..18]
constexpr std::uint32_t FLAG_CAPTURE = 1u << 15;
constexpr std::uint32_t FLAG_EP = 1u << 16;
constexpr std::uint32_t FLAG_CASTLE = 1u << 17;
constexpr std::uint32_t FLAG_DOUBLE = 1u << 18;

using Move = std::uint32_t;
inline Move encodeMove(int from, int to, int promo = 0, std::uint32_t flags = 0) {
    return (std::uint32_t)from | ((std::uint32_t)to << 6) |
           ((std::uint32_t)(promo & 7) << 12) | flags;
}
inline int moveFrom(Move m) { return (int)(m & 63); }
inline int moveTo(Move m) { return (int)((m >> 6) & 63); }
inline int movePromo(Move m) { return (int)((m >> 12) & 7); }
inline bool moveIsCapture(Move m) { return (m & FLAG_CAPTURE) != 0; }
inline bool moveIsEP(Move m) { return (m & FLAG_EP) != 0; }
inline bool moveIsCastle(Move m) { return (m & FLAG_CASTLE) != 0; }
inline bool moveIsDouble(Move m) { return (m & FLAG_DOUBLE) != 0; }

// -----------------------------------------------------------------------------
// Zobrist keys and precomputed attack tables
// -----------------------------------------------------------------------------
U64 ZPiece[2][7][64];
U64 ZSide = 0;
U64 ZCastle[16];
U64 ZEp[8];

U64 KnightAtt[64];
U64 KingAtt[64];
U64 PawnAtt[2][64];
U64 Ray[8][64];
bool DirPositive[8] = { true, false, true, false, true, true, false, false };
U64 FileMask[8];
int CastleMask[64];

static U64 g_rngState = 0x9E3779B97F4A7C15ULL;
static U64 splitmix64() {
    U64 z = (g_rngState += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline U64 bishopAttacks(int sq, U64 occ) {
    U64 att = 0;
    static const int dirs[4] = { 4, 5, 6, 7 };
    for (int d : dirs) {
        U64 r = Ray[d][sq];
        U64 blockers = r & occ;
        if (blockers) {
            int bs = DirPositive[d] ? lsb(blockers) : (63 - __builtin_clzll(blockers));
            r ^= Ray[d][bs];
        }
        att |= r;
    }
    return att;
}

inline U64 rookAttacks(int sq, U64 occ) {
    U64 att = 0;
    static const int dirs[4] = { 0, 1, 2, 3 };
    for (int d : dirs) {
        U64 r = Ray[d][sq];
        U64 blockers = r & occ;
        if (blockers) {
            int bs = DirPositive[d] ? lsb(blockers) : (63 - __builtin_clzll(blockers));
            r ^= Ray[d][bs];
        }
        att |= r;
    }
    return att;
}

inline U64 queenAttacks(int sq, U64 occ) {
    return bishopAttacks(sq, occ) | rookAttacks(sq, occ);
}

void initTables() {
    // rays
    const int dr[8] = { 1, -1, 0, 0, 1, 1, -1, -1 };
    const int dc[8] = { 0, 0, 1, -1, 1, -1, 1, -1 };
    for (int d = 0; d < 8; ++d) {
        for (int sq = 0; sq < 64; ++sq) Ray[d][sq] = 0;
        for (int sq = 0; sq < 64; ++sq) {
            int r = rankOf(sq) + dr[d];
            int c = fileOf(sq) + dc[d];
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                Ray[d][sq] |= BIT(r * 8 + c);
                r += dr[d];
                c += dc[d];
            }
        }
    }
    // knight / king attacks
    const int ndr[8] = { 2, 2, 1, 1, -1, -1, -2, -2 };
    const int ndc[8] = { 1, -1, 2, -2, 2, -2, 1, -1 };
    const int kdr[8] = { 1, 1, 1, 0, 0, -1, -1, -1 };
    const int kdc[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    for (int sq = 0; sq < 64; ++sq) {
        KnightAtt[sq] = KingAtt[sq] = 0;
        int r = rankOf(sq), c = fileOf(sq);
        for (int i = 0; i < 8; ++i) {
            int nr = r + ndr[i], nc = c + ndc[i];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) KnightAtt[sq] |= BIT(nr * 8 + nc);
            nr = r + kdr[i];
            nc = c + kdc[i];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) KingAtt[sq] |= BIT(nr * 8 + nc);
        }
    }
    // pawn attacks
    for (int c = 0; c < 2; ++c) {
        int drp = (c == WHITE) ? 1 : -1;
        for (int sq = 0; sq < 64; ++sq) {
            PawnAtt[c][sq] = 0;
            int r = rankOf(sq) + drp;
            int f = fileOf(sq);
            if (r >= 0 && r < 8) {
                if (f > 0) PawnAtt[c][sq] |= BIT(r * 8 + f - 1);
                if (f < 7) PawnAtt[c][sq] |= BIT(r * 8 + f + 1);
            }
        }
    }
    for (int f = 0; f < 8; ++f) {
        FileMask[f] = 0;
        for (int r = 0; r < 8; ++r) FileMask[f] |= BIT(r * 8 + f);
    }
    for (int i = 0; i < 64; ++i) CastleMask[i] = 15;
    CastleMask[4] &= ~3;   // e1
    CastleMask[7] &= ~1;   // h1
    CastleMask[0] &= ~2;   // a1
    CastleMask[60] &= ~12; // e8
    CastleMask[63] &= ~4;  // h8
    CastleMask[56] &= ~8;  // a8

    // Zobrist
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 7; ++t)
            for (int sq = 0; sq < 64; ++sq) ZPiece[c][t][sq] = splitmix64();
    ZSide = splitmix64();
    for (int i = 0; i < 16; ++i) ZCastle[i] = splitmix64();
    for (int i = 0; i < 8; ++i) ZEp[i] = splitmix64();
}

std::string squareName(int sq) {
    if (sq < 0 || sq > 63) return "-";
    std::string s;
    s += char('a' + fileOf(sq));
    s += char('1' + rankOf(sq));
    return s;
}

int parseSquare(const std::string& s) {
    if (s.size() < 2) return -1;
    int f = std::tolower((unsigned char)s[0]) - 'a';
    int r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return -1;
    return r * 8 + f;
}

inline char promoChar(int type) {
    switch (type) {
        case KNIGHT: return 'n';
        case BISHOP: return 'b';
        case ROOK: return 'r';
        case QUEEN: return 'q';
        default: return 0;
    }
}

inline int charPromo(char c) {
    switch (std::tolower((unsigned char)c)) {
        case 'n': return KNIGHT;
        case 'b': return BISHOP;
        case 'r': return ROOK;
        case 'q': return QUEEN;
        default: return 0;
    }
}

std::string moveToUci(Move m) {
    if (!m) return "0000";
    std::string s = squareName(moveFrom(m)) + squareName(moveTo(m));
    int p = movePromo(m);
    if (p) s += promoChar(p);
    return s;
}

Move parseUciMove(const std::string& s) {
    if (s.size() < 4) return 0;
    int from = parseSquare(s.substr(0, 2));
    int to = parseSquare(s.substr(2, 2));
    if (from < 0 || to < 0) return 0;
    int promo = (s.size() > 4) ? charPromo(s[4]) : 0;
    return encodeMove(from, to, promo);
}

std::mutex g_outMutex;
void uciOut(const std::string& s) {
    std::lock_guard<std::mutex> lock(g_outMutex);
    std::cout << s << std::endl;
}

// -----------------------------------------------------------------------------
// Position
// -----------------------------------------------------------------------------
struct Position {
    U64 bb[2][7];
    U64 occ[2];
    int board[64];
    int side = WHITE;
    int castling = 0;
    int ep = -1;
    int halfmove = 0;
    int fullmove = 1;
    U64 key = 0;
    std::vector<U64> hist;

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = 0;
        for (int i = 0; i < 64; ++i) board[i] = 0;
        side = WHITE;
        castling = 0;
        ep = -1;
        halfmove = 0;
        fullmove = 1;
        key = 0;
        hist.clear();
    }

    void putPiece(int sq, int pc) {
        int c = colorOf(pc), t = typeOf(pc);
        bb[c][t] |= BIT(sq);
        occ[c] |= BIT(sq);
        board[sq] = pc;
    }

    bool epPossible() const {
        if (ep < 0 || ep > 63) return false;
        int capSq = ep + (side == WHITE ? -8 : 8);
        if (capSq < 0 || capSq > 63) return false;
        int want = makePiece(side, PAWN);
        int f = fileOf(capSq);
        if (f > 0 && board[capSq - 1] == want) return true;
        if (f < 7 && board[capSq + 1] == want) return true;
        return false;
    }

    U64 computeKey() const {
        U64 k = 0;
        for (int c = 0; c < 2; ++c)
            for (int t = 1; t < 7; ++t) {
                U64 b = bb[c][t];
                while (b) {
                    int sq = lsb(b);
                    b &= b - 1;
                    k ^= ZPiece[c][t][sq];
                }
            }
        if (side == BLACK) k ^= ZSide;
        k ^= ZCastle[castling];
        if (epPossible()) k ^= ZEp[fileOf(ep)];
        return k;
    }

    void setStart() {
        setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    bool setFen(const std::string& fen) {
        clear();
        std::istringstream ss(fen);
        std::string placement, sideStr, castleStr, epStr;
        int half = 0, full = 1;
        if (!(ss >> placement >> sideStr >> castleStr >> epStr)) return false;
        ss >> half >> full;
        int r = 7, f = 0;
        for (char ch : placement) {
            if (ch == '/') {
                r--;
                f = 0;
                if (r < 0) break;
            } else if (ch >= '1' && ch <= '8') {
                f += ch - '0';
            } else {
                int c = std::isupper((unsigned char)ch) ? WHITE : BLACK;
                int t = NO_TYPE;
                switch (std::tolower((unsigned char)ch)) {
                    case 'p': t = PAWN; break;
                    case 'n': t = KNIGHT; break;
                    case 'b': t = BISHOP; break;
                    case 'r': t = ROOK; break;
                    case 'q': t = QUEEN; break;
                    case 'k': t = KING; break;
                    default: return false;
                }
                if (r < 0 || r > 7 || f < 0 || f > 7) return false;
                putPiece(r * 8 + f, makePiece(c, t));
                f++;
            }
        }
        side = (sideStr == "b") ? BLACK : WHITE;
        castling = 0;
        if (castleStr.find('K') != std::string::npos &&
            board[4] == makePiece(WHITE, KING) && board[7] == makePiece(WHITE, ROOK)) castling |= 1;
        if (castleStr.find('Q') != std::string::npos &&
            board[4] == makePiece(WHITE, KING) && board[0] == makePiece(WHITE, ROOK)) castling |= 2;
        if (castleStr.find('k') != std::string::npos &&
            board[60] == makePiece(BLACK, KING) && board[63] == makePiece(BLACK, ROOK)) castling |= 4;
        if (castleStr.find('q') != std::string::npos &&
            board[60] == makePiece(BLACK, KING) && board[56] == makePiece(BLACK, ROOK)) castling |= 8;
        ep = -1;
        if (epStr != "-") {
            int s = parseSquare(epStr);
            int wantRank = (side == WHITE) ? 5 : 2;
            if (s >= 0 && rankOf(s) == wantRank) {
                int capSq = s + (side == WHITE ? -8 : 8);
                if (board[s] == 0 && capSq >= 0 && capSq < 64 &&
                    board[capSq] == makePiece(side ^ 1, PAWN)) ep = s;
            }
        }
        halfmove = std::max(0, half);
        fullmove = std::max(1, full);
        hist.clear();
        key = computeKey();
        hist.push_back(key);
        return true;
    }

    bool isRepetition() const {
        int n = (int)hist.size();
        if (n < 2) return false;
        int limit = std::min(n - 1, halfmove + 1);
        for (int i = 1; i <= limit; ++i)
            if (hist[n - 1 - i] == hist[n - 1]) return true;
        return false;
    }

    int repetitionCount() const {
        int n = (int)hist.size();
        if (n < 2) return 1;
        int limit = std::min(n - 1, halfmove + 1);
        int count = 1;
        for (int i = 1; i <= limit; ++i)
            if (hist[n - 1 - i] == hist[n - 1]) count++;
        return count;
    }

    // FIDE threefold claim; search deliberately treats the first repetition as
    // a draw (twofold) so the engine never walks into a repetition blindly.
    bool isThreefold() const { return repetitionCount() >= 3; }

    bool insufficientMaterial() const {
        if (bb[0][PAWN] || bb[1][PAWN] || bb[0][ROOK] || bb[1][ROOK] ||
            bb[0][QUEEN] || bb[1][QUEEN]) return false;
        int wN = popcount(bb[0][KNIGHT]), wB = popcount(bb[0][BISHOP]);
        int bN = popcount(bb[1][KNIGHT]), bB = popcount(bb[1][BISHOP]);
        if (wN + wB + bN + bB == 0) return true;
        if (wN + wB <= 1 && bN + bB == 0) return true;
        if (bN + bB <= 1 && wN + wB == 0) return true;
        if (wN == 0 && bN == 0 && wB == 1 && bB == 1) {
            int ws = lsb(bb[0][BISHOP]);
            int bs = lsb(bb[1][BISHOP]);
            if (((rankOf(ws) + fileOf(ws)) & 1) == ((rankOf(bs) + fileOf(bs)) & 1)) return true;
        }
        return false;
    }

    int kingSquare(int c) const {
        U64 k = bb[c][KING];
        return k ? lsb(k) : -1;
    }
};

inline bool isAttacked(const Position& p, int sq, int by) {
    if (PawnAtt[by ^ 1][sq] & p.bb[by][PAWN]) return true;
    if (KnightAtt[sq] & p.bb[by][KNIGHT]) return true;
    if (KingAtt[sq] & p.bb[by][KING]) return true;
    U64 all = p.occ[0] | p.occ[1];
    if (bishopAttacks(sq, all) & (p.bb[by][BISHOP] | p.bb[by][QUEEN])) return true;
    if (rookAttacks(sq, all) & (p.bb[by][ROOK] | p.bb[by][QUEEN])) return true;
    return false;
}

inline bool inCheck(const Position& p, int color) {
    int ks = p.kingSquare(color);
    return ks >= 0 && isAttacked(p, ks, color ^ 1);
}

// -----------------------------------------------------------------------------
// Move generation
// -----------------------------------------------------------------------------
struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;
    void add(Move m) {
        if (count < MAX_MOVES) moves[count++] = m;
    }
};

inline void removeRaw(Position& p, int sq, int pc) {
    U64 b = BIT(sq);
    int c = colorOf(pc), t = typeOf(pc);
    p.bb[c][t] &= ~b;
    p.occ[c] &= ~b;
    p.board[sq] = 0;
}

inline void addRaw(Position& p, int sq, int pc) {
    U64 b = BIT(sq);
    int c = colorOf(pc), t = typeOf(pc);
    p.bb[c][t] |= b;
    p.occ[c] |= b;
    p.board[sq] = pc;
}

void generateMoves(const Position& p, MoveList& list, bool capturesOnly = false) {
    const int us = p.side;
    const int them = us ^ 1;
    const U64 all = p.occ[0] | p.occ[1];
    const U64 own = p.occ[us];
    const U64 enemy = p.occ[them];
    const int dir = (us == WHITE) ? 8 : -8;
    const int startRank = (us == WHITE) ? 1 : 6;
    const int promoRank = (us == WHITE) ? 7 : 0;

    // Pawns
    U64 pawns = p.bb[us][PAWN];
    while (pawns) {
        int from = lsb(pawns);
        pawns &= pawns - 1;
        int r = rankOf(from), f = fileOf(from);
        int one = from + dir;
        if (one >= 0 && one < 64) {
            if (!(all & BIT(one))) {
                if (rankOf(one) == promoRank) {
                    list.add(encodeMove(from, one, QUEEN));
                    list.add(encodeMove(from, one, ROOK));
                    list.add(encodeMove(from, one, BISHOP));
                    list.add(encodeMove(from, one, KNIGHT));
                } else if (!capturesOnly) {
                    list.add(encodeMove(from, one));
                    int two = from + 2 * dir;
                    if (r == startRank && two >= 0 && two < 64 && !(all & BIT(two)))
                        list.add(encodeMove(from, two, 0, FLAG_DOUBLE));
                }
            }
        }
        int nr = r + (us == WHITE ? 1 : -1);
        if (nr >= 0 && nr < 8) {
            for (int df = -1; df <= 1; df += 2) {
                int nf = f + df;
                if (nf < 0 || nf > 7) continue;
                int to = nr * 8 + nf;
                int target = p.board[to];
                if (target && colorOf(target) == them) {
                    if (nr == promoRank) {
                        list.add(encodeMove(from, to, QUEEN, FLAG_CAPTURE));
                        list.add(encodeMove(from, to, ROOK, FLAG_CAPTURE));
                        list.add(encodeMove(from, to, BISHOP, FLAG_CAPTURE));
                        list.add(encodeMove(from, to, KNIGHT, FLAG_CAPTURE));
                    } else {
                        list.add(encodeMove(from, to, 0, FLAG_CAPTURE));
                    }
                } else if (p.ep == to && p.ep >= 0) {
                    int capSq = to + (us == WHITE ? -8 : 8);
                    if (capSq >= 0 && capSq < 64 && p.board[capSq] == makePiece(them, PAWN))
                        list.add(encodeMove(from, to, 0, FLAG_CAPTURE | FLAG_EP));
                }
            }
        }
    }

    // Knights
    U64 knights = p.bb[us][KNIGHT];
    while (knights) {
        int from = lsb(knights);
        knights &= knights - 1;
        U64 att = KnightAtt[from] & ~own;
        while (att) {
            int to = lsb(att);
            att &= att - 1;
            bool cap = (enemy & BIT(to)) != 0;
            if (!capturesOnly || cap) list.add(encodeMove(from, to, 0, cap ? FLAG_CAPTURE : 0));
        }
    }

    // Bishops and queens (diagonal)
    for (int t : { BISHOP, QUEEN }) {
        U64 pieces = p.bb[us][t];
        while (pieces) {
            int from = lsb(pieces);
            pieces &= pieces - 1;
            U64 att = bishopAttacks(from, all) & ~own;
            while (att) {
                int to = lsb(att);
                att &= att - 1;
                bool cap = (enemy & BIT(to)) != 0;
                if (!capturesOnly || cap) list.add(encodeMove(from, to, 0, cap ? FLAG_CAPTURE : 0));
            }
        }
    }

    // Rooks and queens (orthogonal)
    for (int t : { ROOK, QUEEN }) {
        U64 pieces = p.bb[us][t];
        while (pieces) {
            int from = lsb(pieces);
            pieces &= pieces - 1;
            U64 att = rookAttacks(from, all) & ~own;
            while (att) {
                int to = lsb(att);
                att &= att - 1;
                bool cap = (enemy & BIT(to)) != 0;
                if (!capturesOnly || cap) list.add(encodeMove(from, to, 0, cap ? FLAG_CAPTURE : 0));
            }
        }
    }

    // King and castling
    int ksq = p.kingSquare(us);
    if (ksq >= 0) {
        U64 att = KingAtt[ksq] & ~own;
        while (att) {
            int to = lsb(att);
            att &= att - 1;
            bool cap = (enemy & BIT(to)) != 0;
            if (!capturesOnly || cap) list.add(encodeMove(ksq, to, 0, cap ? FLAG_CAPTURE : 0));
        }
        if (!capturesOnly) {
            if (us == WHITE) {
                if ((p.castling & 1) && !(all & (BIT(5) | BIT(6))) &&
                    (p.bb[WHITE][ROOK] & BIT(7)) &&
                    !isAttacked(p, 4, BLACK) && !isAttacked(p, 5, BLACK) && !isAttacked(p, 6, BLACK))
                    list.add(encodeMove(4, 6, 0, FLAG_CASTLE));
                if ((p.castling & 2) && !(all & (BIT(1) | BIT(2) | BIT(3))) &&
                    (p.bb[WHITE][ROOK] & BIT(0)) &&
                    !isAttacked(p, 4, BLACK) && !isAttacked(p, 3, BLACK) && !isAttacked(p, 2, BLACK))
                    list.add(encodeMove(4, 2, 0, FLAG_CASTLE));
            } else {
                if ((p.castling & 4) && !(all & (BIT(61) | BIT(62))) &&
                    (p.bb[BLACK][ROOK] & BIT(63)) &&
                    !isAttacked(p, 60, WHITE) && !isAttacked(p, 61, WHITE) && !isAttacked(p, 62, WHITE))
                    list.add(encodeMove(60, 62, 0, FLAG_CASTLE));
                if ((p.castling & 8) && !(all & (BIT(57) | BIT(58) | BIT(59))) &&
                    (p.bb[BLACK][ROOK] & BIT(56)) &&
                    !isAttacked(p, 60, WHITE) && !isAttacked(p, 59, WHITE) && !isAttacked(p, 58, WHITE))
                    list.add(encodeMove(60, 58, 0, FLAG_CASTLE));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Make / unmake
// -----------------------------------------------------------------------------
struct Undo {
    U64 key;
    int castling;
    int ep;
    int halfmove;
    int fullmove;
    int capturedSq;
    int capturedPiece;
    int movedPiece;
    int placedPiece;
};

Undo makeMove(Position& p, Move m) {
    Undo u;
    u.key = p.key;
    u.castling = p.castling;
    u.ep = p.ep;
    u.halfmove = p.halfmove;
    u.fullmove = p.fullmove;
    u.capturedSq = -1;
    u.capturedPiece = 0;

    const int us = p.side;
    const int them = us ^ 1;
    const int from = moveFrom(m);
    const int to = moveTo(m);
    const int promo = movePromo(m);
    const int pc = p.board[from];
    u.movedPiece = pc;
    u.placedPiece = promo ? makePiece(us, promo) : pc;

    bool oldEpHashed = p.epPossible();
    if (oldEpHashed) p.key ^= ZEp[fileOf(p.ep)];

    // Captures
    if (moveIsCapture(m)) {
        int capSq = moveIsEP(m) ? (to + (us == WHITE ? -8 : 8)) : to;
        int capPc = p.board[capSq];
        if (capPc) {
            u.capturedSq = capSq;
            u.capturedPiece = capPc;
            removeRaw(p, capSq, capPc);
            p.key ^= ZPiece[colorOf(capPc)][typeOf(capPc)][capSq];
        }
    }

    removeRaw(p, from, pc);
    p.key ^= ZPiece[us][typeOf(pc)][from];
    addRaw(p, to, u.placedPiece);
    p.key ^= ZPiece[us][typeOf(u.placedPiece)][to];

    // Rook movement for castling
    if (moveIsCastle(m)) {
        int rf, rt;
        if (us == WHITE) {
            if (to > from) { rf = 7; rt = 5; } else { rf = 0; rt = 3; }
        } else {
            if (to > from) { rf = 63; rt = 61; } else { rf = 56; rt = 59; }
        }
        int rook = p.board[rf];
        if (rook) {
            removeRaw(p, rf, rook);
            p.key ^= ZPiece[us][ROOK][rf];
            addRaw(p, rt, rook);
            p.key ^= ZPiece[us][ROOK][rt];
        }
    }

    int newCastling = p.castling & CastleMask[from] & CastleMask[to];
    if (newCastling != p.castling) {
        p.key ^= ZCastle[p.castling] ^ ZCastle[newCastling];
        p.castling = newCastling;
    }

    if (typeOf(pc) == PAWN || moveIsCapture(m)) p.halfmove = 0;
    else p.halfmove++;

    p.ep = -1;
    if (moveIsDouble(m)) p.ep = (from + to) / 2;

    p.side = them;
    p.key ^= ZSide;
    if (p.epPossible()) p.key ^= ZEp[fileOf(p.ep)];
    if (us == BLACK) p.fullmove++;

    p.hist.push_back(p.key);
    return u;
}

void unmakeMove(Position& p, Move m, const Undo& u) {
    const int us = p.side ^ 1;
    const int from = moveFrom(m);
    const int to = moveTo(m);
    const int placed = p.board[to] ? p.board[to] : u.placedPiece;

    removeRaw(p, to, placed);
    addRaw(p, from, u.movedPiece);

    if (moveIsCastle(m)) {
        int rf, rt;
        if (us == WHITE) {
            if (to > from) { rf = 7; rt = 5; } else { rf = 0; rt = 3; }
        } else {
            if (to > from) { rf = 63; rt = 61; } else { rf = 56; rt = 59; }
        }
        int rook = p.board[rt];
        if (rook) {
            removeRaw(p, rt, rook);
            addRaw(p, rf, rook);
        }
    }

    if (u.capturedSq >= 0 && u.capturedPiece)
        addRaw(p, u.capturedSq, u.capturedPiece);

    p.castling = u.castling;
    p.ep = u.ep;
    p.halfmove = u.halfmove;
    p.fullmove = u.fullmove;
    p.side = us;
    p.key = u.key;
    if (!p.hist.empty()) p.hist.pop_back();
}

struct NullUndo {
    U64 key;
    int ep;
    int halfmove;
    int side;
};

NullUndo makeNull(Position& p) {
    NullUndo u{ p.key, p.ep, p.halfmove, p.side };
    if (p.epPossible()) p.key ^= ZEp[fileOf(p.ep)];
    p.ep = -1;
    p.key ^= ZSide;
    p.side ^= 1;
    p.hist.push_back(p.key);
    return u;
}

void unmakeNull(Position& p, const NullUndo& u) {
    p.key = u.key;
    p.ep = u.ep;
    p.halfmove = u.halfmove;
    p.side = u.side;
    if (!p.hist.empty()) p.hist.pop_back();
}

std::vector<Move> legalMoves(Position& p) {
    MoveList list;
    generateMoves(p, list, false);
    std::vector<Move> out;
    out.reserve(list.count);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        Undo u = makeMove(p, m);
        if (!inCheck(p, p.side ^ 1)) out.push_back(m);
        unmakeMove(p, m, u);
    }
    return out;
}

bool applyUciMove(Position& p, const std::string& s) {
    Move wanted = parseUciMove(s);
    if (!wanted) return false;
    MoveList list;
    generateMoves(p, list, false);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (moveFrom(m) != moveFrom(wanted) || moveTo(m) != moveTo(wanted)) continue;
        if (movePromo(m) != movePromo(wanted)) continue;
        Undo u = makeMove(p, m);
        if (!inCheck(p, p.side ^ 1)) return true;
        unmakeMove(p, m, u);
    }
    return false;
}

std::uint64_t perft(Position& p, int depth) {
    if (depth <= 0) return 1;
    MoveList list;
    generateMoves(p, list, false);
    std::uint64_t total = 0;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        Undo u = makeMove(p, m);
        if (!inCheck(p, p.side ^ 1)) {
            if (depth == 1) total += 1;
            else total += perft(p, depth - 1);
        }
        unmakeMove(p, m, u);
    }
    return total;
}

// -----------------------------------------------------------------------------
// Evaluation: tapered PST, material, pawn structure
// Pieces are listed from rank 8 down to rank 1 for the white side.
// -----------------------------------------------------------------------------
static const int PST_MG[7][64] = {
    { 0 }, // NO_TYPE
    {   // PAWN
         0,   0,   0,   0,   0,   0,   0,   0,
        98, 134,  61,  95,  68, 126,  34, -11,
        -6,   7,  26,  31,  65,  56,  25, -20,
       -14,  13,   6,  21,  23,  12,  17, -23,
       -27,  -2,  -5,  12,  17,   6,  10, -25,
       -26,  -4,  -4, -10,   3,   3,  33, -12,
       -35,  -1, -20, -23, -15,  24,  38, -22,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    {   // KNIGHT
      -167, -89, -34, -49,  61, -97, -15, -107,
       -73, -41,  72,  36,  23,  62,   7,  -17,
       -47,  60,  37,  65,  84, 129,  73,   44,
        -9,  17,  19,  53,  37,  69,  18,   22,
       -13,   4,  16,  13,  28,  19,  21,   -8,
       -23,  -9,  12,  10,  19,  17,  25,  -16,
       -29, -53, -12,  -3,  -1,  18, -14,  -19,
      -105, -21, -58, -33, -17, -28, -19,  -23
    },
    {   // BISHOP
       -29,   4, -82, -37, -25, -42,   7,   -8,
       -26,  16, -18, -13,  30,  59,  18,  -47,
       -16,  37,  43,  40,  35,  50,  37,   -2,
        -4,   5,  19,  50,  37,  37,   7,   -2,
        -6,  13,  13,  26,  34,  12,  10,    4,
         0,  15,  15,  15,  14,  27,  18,   10,
         4,  15,  16,   0,   7,  21,  33,    1,
       -33,  -3, -14, -21, -13, -12, -39,  -21
    },
    {   // ROOK
        32,  42,  32,  51,  63,   9,  31,  43,
        27,  32,  58,  62,  80,  67,  26,  44,
        -5,  19,  26,  36,  17,  45,  61,  16,
       -24, -11,   7,  26,  24,  35,  -8, -20,
       -36, -26, -12,  -1,   9,  -7,   6, -23,
       -45, -25, -16, -17,   3,   0,  -5, -33,
       -44, -16, -20,  -9,  -1,  11,  -6, -71,
       -19, -13,   1,  17,  16,   7, -37, -26
    },
    {   // QUEEN
       -28,   0,  29,  12,  59,  44,  43,  45,
       -24, -39,  -5,   1, -16,  57,  28,  54,
       -13, -17,   7,   8,  29,  56,  47,  57,
       -27, -27, -16, -16,  -1,  17,  -2,   1,
        -9,  -1,  -1,   4,  -2,  10,  -3,  -2,
       -12,  -6,   4,   0,  -6,  -4,   4,   2,
       -12,  -9,  -2,  -6,   1,  -3,  -4,  -4,
       -17, -20, -12,  -8,  -6,  -4,  -1, -18
    },
    {   // KING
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

static const int PST_EG[7][64] = {
    { 0 },
    {   // PAWN
         0,    0,    0,    0,    0,    0,    0,    0,
       178,  173,  158,  134,  147,  132,  165,  187,
        94,  100,   85,   67,   56,   53,   82,   84,
        32,   24,   13,    5,   -2,    4,   17,   17,
        13,    9,   -3,   -7,   -7,   -8,    3,   -1,
         4,    7,   -6,    1,    0,   -5,   -1,   -8,
        13,    8,    8,   10,   13,    0,    2,   -7,
         0,    0,    0,    0,    0,    0,    0,    0
    },
    {   // KNIGHT
       -58, -38, -13, -28, -31, -27, -63, -99,
       -25,  -8, -25,  -2,  -9, -25, -24, -52,
       -24, -20,  10,   9,  -1,  -9, -19, -41,
       -17,   3,  22,  22,  22,  11,   8, -18,
       -18,  -6,  16,  25,  16,  17,   4, -18,
       -23,  -3,  -1,  15,  10,  -3, -20, -22,
       -42, -20, -10,  -5,  -2, -20, -23, -44,
       -29, -51, -23, -15, -22, -18, -50, -64
    },
    {   // BISHOP
       -14, -21, -11,  -8,  -7,  -9, -17, -24,
        -8,  -4,   7, -12,  -3, -13,  -4, -14,
         2,  -8,   0,  -1,  -2,   6,   0,   4,
        -3,   9,  12,   9,  14,  10,   3,   2,
        -6,   3,  13,  19,   7,  10,  -3,  -9,
       -12,  -3,   8,  10,  13,   3,  -7, -15,
       -14, -18,  -7,  -1,   4,  -9, -15, -27,
       -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    {   // ROOK
        13,  10,  18,  15,  12,  12,   8,   5,
        11,  13,  13,  11,  -3,   3,   8,   3,
         7,   7,   7,   5,   4,  -3,  -5,  -3,
         4,   3,  13,   1,   2,   1,  -1,   2,
         3,   5,   8,   4,  -5,  -6,  -8, -11,
        -4,   0,  -5,  -1,  -7, -12,  -8, -16,
        -6,  -6,   0,   2,  -9,  -9, -11,  -3,
        -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    {   // QUEEN
        -9,  22,  22,  27,  27,  19,  10,  20,
       -17,  20,  32,  41,  58,  25,  30,   0,
       -20,   6,   9,  49,  47,  35,  19,   9,
         3,  22,  24,  45,  57,  40,  57,  36,
       -18,  28,  19,  47,  31,  34,  39,  23,
       -16, -27,  15,   6,   9,  17,  10,   5,
       -22, -23, -30, -16, -16, -23, -36, -32,
       -33, -28, -22, -43,  -5, -32, -20, -41
    },
    {   // KING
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

const int PieceValue[7] = { 0, 100, 320, 330, 500, 900, 0 };

inline int pstIndex(int sq, int color) {
    int s = (color == WHITE) ? sq : (sq ^ 56);
    return (7 - rankOf(s)) * 8 + fileOf(s);
}

int evaluate(const Position& p) {
    int mg[2] = { 0, 0 };
    int eg[2] = { 0, 0 };
    int phase = 0;

    for (int c = 0; c < 2; ++c) {
        for (int t = PAWN; t <= KING; ++t) {
            U64 b = p.bb[c][t];
            while (b) {
                int sq = lsb(b);
                b &= b - 1;
                int idx = pstIndex(sq, c);
                mg[c] += PieceValue[t] + PST_MG[t][idx];
                eg[c] += PieceValue[t] + PST_EG[t][idx];
            }
        }
        if (popcount(p.bb[c][BISHOP]) >= 2) {
            mg[c] += 30;
            eg[c] += 45;
        }
        phase += popcount(p.bb[c][KNIGHT]) + popcount(p.bb[c][BISHOP]);
        phase += 2 * popcount(p.bb[c][ROOK]) + 4 * popcount(p.bb[c][QUEEN]);

        // Pawn structure
        U64 pawns = p.bb[c][PAWN];
        U64 scan = pawns;
        while (scan) {
            int sq = lsb(scan);
            scan &= scan - 1;
            int f = fileOf(sq), r = rankOf(sq);
            if (pawns & FileMask[f] & ~BIT(sq)) {
                mg[c] -= 10;
                eg[c] -= 20;
            }
            U64 adjacent = 0;
            if (f > 0) adjacent |= FileMask[f - 1];
            if (f < 7) adjacent |= FileMask[f + 1];
            if (!(pawns & adjacent)) {
                mg[c] -= 12;
                eg[c] -= 18;
            }
            bool passed = true;
            for (int df = -1; df <= 1 && passed; ++df) {
                int nf = f + df;
                if (nf < 0 || nf > 7) continue;
                int rr = r + (c == WHITE ? 1 : -1);
                while (rr >= 0 && rr < 8) {
                    if (p.board[rr * 8 + nf] == makePiece(c ^ 1, PAWN)) {
                        passed = false;
                        break;
                    }
                    rr += (c == WHITE ? 1 : -1);
                }
            }
            if (passed) {
                static const int passedMg[8] = { 0, 5, 10, 20, 35, 60, 100, 0 };
                static const int passedEg[8] = { 0, 10, 20, 35, 60, 100, 160, 0 };
                int rel = (c == WHITE) ? r : (7 - r);
                mg[c] += passedMg[rel];
                eg[c] += passedEg[rel];
            }
        }

        // Rooks on open / semi-open files
        U64 rooks = p.bb[c][ROOK];
        while (rooks) {
            int sq = lsb(rooks);
            rooks &= rooks - 1;
            int f = fileOf(sq);
            if (!(p.bb[0][PAWN] & FileMask[f]) && !(p.bb[1][PAWN] & FileMask[f])) {
                mg[c] += 18;
                eg[c] += 8;
            } else if (!(p.bb[c][PAWN] & FileMask[f])) {
                mg[c] += 8;
                eg[c] += 4;
            }
        }
    }

    phase = std::min(phase, 24);
    int mgScore = mg[WHITE] - mg[BLACK];
    int egScore = eg[WHITE] - eg[BLACK];
    int score = (mgScore * phase + egScore * (24 - phase)) / 24;
    if (p.side == BLACK) score = -score;
    score += 10; // tempo for the side to move
    return score;
}

// -----------------------------------------------------------------------------
// Transposition table
// -----------------------------------------------------------------------------
enum TTFlagBits { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    U64 key = 0;
    std::uint32_t move = 0;
    std::int16_t score = 0;
    std::uint8_t depth = 0;
    std::uint8_t flag = TT_NONE;
    std::uint8_t age = 0;
    std::uint8_t pad = 0;
};

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }

    void resize(int mb) {
        if (mb < 1) mb = 1;
        if (mb > 2048) mb = 2048;
        std::size_t bytes = (std::size_t)mb * 1024ULL * 1024ULL;
        std::size_t n = bytes / sizeof(TTEntry);
        std::size_t cap = 1;
        while (cap * 2 <= n) cap *= 2;
        if (cap < 1024) cap = 1024;
        entries.assign(cap, TTEntry());
        mask = cap - 1;
        generation = 0;
    }

    void clear() {
        std::fill(entries.begin(), entries.end(), TTEntry());
        generation = 0;
    }

    void newSearch() { generation++; }

    TTEntry* probe(U64 key) {
        TTEntry& e = entries[key & mask];
        return (e.key == key && e.flag != TT_NONE) ? &e : nullptr;
    }

    void store(U64 key, Move move, int score, int depth, int flag) {
        TTEntry& e = entries[key & mask];
        // Prefer deep entries from the same generation; always overwrite stale keys.
        if (e.key == key && e.age == generation && e.depth > depth + 3) return;
        if (e.key == key && e.age == generation && e.depth > depth && flag != TT_EXACT) return;
        if (depth < 0) depth = 0;
        if (depth > 255) depth = 255;
        e.key = key;
        e.move = move;
        e.score = (std::int16_t)score;
        e.depth = (std::uint8_t)depth;
        e.flag = (std::uint8_t)flag;
        e.age = generation;
    }

    int hashfull() const {
        std::size_t n = std::min<std::size_t>(entries.size(), 1000);
        if (n == 0) return 0;
        int used = 0;
        for (std::size_t i = 0; i < n; ++i)
            if (entries[i].key != 0 && entries[i].age == generation) used++;
        return used * 1000 / (int)n;
    }

private:
    std::vector<TTEntry> entries;
    std::size_t mask = 0;
    std::uint8_t generation = 0;
};

// -----------------------------------------------------------------------------
// Search
// -----------------------------------------------------------------------------
struct SearchSettings {
    long long softMs = 0;
    long long hardMs = 0;
    bool useTime = false;
    bool infinite = false;
    int maxDepth = 64;
    int moveOverhead = 30;
};

inline int scoreToTT(int score, int ply) {
    if (score >= MATE_THRESHOLD) return score + ply;
    if (score <= -MATE_THRESHOLD) return score - ply;
    return score;
}

inline int scoreFromTT(int score, int ply) {
    if (score >= MATE_THRESHOLD) return score - ply;
    if (score <= -MATE_THRESHOLD) return score + ply;
    return score;
}

class Searcher {
public:
    TranspositionTable* tt = nullptr;
    std::atomic<bool>* stopRequested = nullptr;

    Searcher() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }

    Move search(Position rootPos, const SearchSettings& settings);

private:
    Position pos;
    SearchSettings cfg;
    std::chrono::steady_clock::time_point startTime;
    long long timeSoft = 0;
    long long timeHard = 0;
    bool timeLimited = false;
    bool infiniteMode = false;
    bool stopped = false;
    std::uint64_t nodes = 0;
    int seldepth = 0;
    int maxDepth = 64;
    int completedDepth = 0;
    Move previousBest = 0;
    Move killers[MAX_PLY][2];
    int history[2][64][64];

    long long elapsedMs() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - startTime).count();
    }

    bool shouldStop() {
        if (stopped) return true;
        if (stopRequested && stopRequested->load(std::memory_order_relaxed)) {
            stopped = true;
            return true;
        }
        if (timeLimited && elapsedMs() >= timeHard) {
            stopped = true;
            return true;
        }
        return false;
    }

    int scoreMove(Move m, Move ttMove, int ply) const;
    int quiescence(int alpha, int beta, int ply);
    int negamax(int depth, int alpha, int beta, int ply);
    Move searchRoot(int depth, int& outScore);
    std::vector<Move> extractPV(Position start, Move first) const;
    void printInfo(int depth, int score, Move best);

    bool hasNonPawnMaterial(int color) const {
        return (pos.bb[color][KNIGHT] | pos.bb[color][BISHOP] |
                pos.bb[color][ROOK] | pos.bb[color][QUEEN]) != 0;
    }
};

int Searcher::scoreMove(Move m, Move ttMove, int ply) const {
    if (m == ttMove) return 200000000;
    int from = moveFrom(m), to = moveTo(m);
    int promo = movePromo(m);
    int score = 0;
    if (moveIsCapture(m)) {
        int victim = moveIsEP(m) ? PAWN : typeOf(pos.board[to]);
        int attacker = typeOf(pos.board[from]);
        score += 1000000 + victim * 32 - attacker;
    }
    if (promo) score += 2000000 + PieceValue[promo] * 4;
    if (score == 0) {
        if (ply >= 0 && ply < MAX_PLY && m == killers[ply][0]) score = 900000;
        else if (ply >= 0 && ply < MAX_PLY && m == killers[ply][1]) score = 800000;
        else {
            int h = history[pos.side][from][to];
            score = std::min(h, 700000);
        }
    }
    return score;
}

int Searcher::quiescence(int alpha, int beta, int ply) {
    if ((nodes++ & 2047) == 0 && shouldStop()) return 0;
    if (stopped) return 0;
    if (ply > seldepth) seldepth = ply;
    if (ply >= MAX_PLY - 1) return evaluate(pos);
    if (pos.halfmove >= 100 || pos.isRepetition()) return 0;

    const int us = pos.side;
    const bool check = inCheck(pos, us);
    int stand = -INF;
    int best;
    int legal = 0;
    MoveList ml;

    if (!check) {
        stand = evaluate(pos);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
        generateMoves(pos, ml, true);
    } else {
        best = -INF;
        generateMoves(pos, ml, false);
    }

    int scores[MAX_MOVES];
    for (int i = 0; i < ml.count; ++i) scores[i] = scoreMove(ml.moves[i], 0, ply);

    for (int i = 0; i < ml.count; ++i) {
        int bi = i;
        for (int j = i + 1; j < ml.count; ++j)
            if (scores[j] > scores[bi]) bi = j;
        if (bi != i) {
            std::swap(ml.moves[i], ml.moves[bi]);
            std::swap(scores[i], scores[bi]);
        }
        Move m = ml.moves[i];

        if (!check) {
            int victim = moveIsEP(m) ? PAWN : typeOf(pos.board[moveTo(m)]);
            if (!movePromo(m) && victim && stand + PieceValue[victim] + 200 < alpha)
                continue;
        }

        Undo u = makeMove(pos, m);
        if (inCheck(pos, us)) {
            unmakeMove(pos, m, u);
            continue;
        }
        legal++;
        int score = -quiescence(-beta, -alpha, ply + 1);
        unmakeMove(pos, m, u);
        if (stopped) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }
    if (check && legal == 0) return -MATE + ply;
    return best;
}

int Searcher::negamax(int depth, int alpha, int beta, int ply) {
    if ((nodes++ & 2047) == 0 && shouldStop()) return 0;
    if (stopped) return 0;
    if (ply > seldepth) seldepth = ply;
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    if (ply > 0 && (pos.halfmove >= 100 || pos.isRepetition() || pos.insufficientMaterial()))
        return 0;

    const int us = pos.side;
    const bool check = inCheck(pos, us);
    if (check) depth++;
    if (depth <= 0) return quiescence(alpha, beta, ply);

    const int origAlpha = alpha;
    TTEntry* tte = tt ? tt->probe(pos.key) : nullptr;
    Move ttMove = tte ? tte->move : 0;
    if (tte && tte->depth >= depth && ply > 0) {
        int sc = scoreFromTT(tte->score, ply);
        if (tte->flag == TT_EXACT) return sc;
        if (tte->flag == TT_LOWER && sc > alpha) alpha = sc;
        else if (tte->flag == TT_UPPER && sc < beta) beta = sc;
        if (alpha >= beta) return sc;
    }

    if (!check && depth >= 3 && hasNonPawnMaterial(us)) {
        int staticEval = evaluate(pos);
        if (staticEval >= beta) {
            NullUndo nu = makeNull(pos);
            int R = 2 + depth / 6;
            int sc = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1);
            unmakeNull(pos, nu);
            if (stopped) return 0;
            if (sc >= beta) return beta;
        }
    }

    MoveList ml;
    generateMoves(pos, ml, false);
    int scores[MAX_MOVES];
    for (int i = 0; i < ml.count; ++i) scores[i] = scoreMove(ml.moves[i], ttMove, ply);

    int legal = 0;
    int bestScore = -INF;
    Move bestMove = 0;

    for (int i = 0; i < ml.count; ++i) {
        int bi = i;
        for (int j = i + 1; j < ml.count; ++j)
            if (scores[j] > scores[bi]) bi = j;
        if (bi != i) {
            std::swap(ml.moves[i], ml.moves[bi]);
            std::swap(scores[i], scores[bi]);
        }
        Move m = ml.moves[i];
        const bool quiet = !moveIsCapture(m) && !movePromo(m);

        Undo u = makeMove(pos, m);
        if (inCheck(pos, us)) {
            unmakeMove(pos, m, u);
            continue;
        }
        legal++;

        int score;
        if (legal == 1) {
            score = -negamax(depth - 1, -beta, -alpha, ply + 1);
        } else {
            int reduction = 0;
            if (depth >= 3 && legal > 3 && quiet && !check) {
                reduction = 1;
                if (depth >= 6) reduction++;
                if (legal > 10) reduction++;
                reduction = std::min(reduction, depth - 2);
            }
            score = -negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
            if (score > alpha && reduction > 0 && !stopped)
                score = -negamax(depth - 1, -alpha - 1, -alpha, ply + 1);
            if (score > alpha && score < beta && !stopped)
                score = -negamax(depth - 1, -beta, -alpha, ply + 1);
        }

        unmakeMove(pos, m, u);
        if (stopped) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
        }
        if (score > alpha) {
            alpha = score;
            if (alpha >= beta) {
                if (quiet && ply >= 0 && ply < MAX_PLY) {
                    if (killers[ply][0] != m) {
                        killers[ply][1] = killers[ply][0];
                        killers[ply][0] = m;
                    }
                    int& h = history[us][moveFrom(m)][moveTo(m)];
                    h = std::min(h + depth * depth, 500000);
                }
                break;
            }
        }
    }

    if (legal == 0) return check ? (-MATE + ply) : 0;

    if (!stopped && tt) {
        int flag = (bestScore <= origAlpha) ? TT_UPPER
                 : (bestScore >= beta ? TT_LOWER : TT_EXACT);
        tt->store(pos.key, bestMove, scoreToTT(bestScore, ply), depth, flag);
    }
    return bestScore;
}

Move Searcher::searchRoot(int depth, int& outScore) {
    outScore = 0;
    MoveList ml;
    generateMoves(pos, ml, false);

    TTEntry* rootEntry = tt ? tt->probe(pos.key) : nullptr;
    Move ttMove = rootEntry ? rootEntry->move : 0;
    if (!ttMove) ttMove = previousBest;

    std::vector<Move> moves;
    std::vector<int> scores;
    moves.reserve(ml.count);
    scores.reserve(ml.count);
    const int us = pos.side;
    for (int i = 0; i < ml.count; ++i) {
        Move m = ml.moves[i];
        Undo u = makeMove(pos, m);
        bool legal = !inCheck(pos, us);
        unmakeMove(pos, m, u);
        if (!legal) continue;
        moves.push_back(m);
        scores.push_back(scoreMove(m, ttMove, 0));
    }
    if (moves.empty()) return 0;

    int alpha = -INF, beta = INF;
    int bestScore = -INF;
    Move bestMove = moves[0];

    for (int i = 0; i < (int)moves.size(); ++i) {
        int bi = i;
        for (int j = i + 1; j < (int)moves.size(); ++j)
            if (scores[j] > scores[bi]) bi = j;
        if (bi != i) {
            std::swap(moves[i], moves[bi]);
            std::swap(scores[i], scores[bi]);
        }

        Move m = moves[i];
        Undo u = makeMove(pos, m);
        int score;
        if (i == 0) {
            score = -negamax(depth - 1, -beta, -alpha, 1);
        } else {
            score = -negamax(depth - 1, -alpha - 1, -alpha, 1);
            if (score > alpha && !stopped)
                score = -negamax(depth - 1, -beta, -alpha, 1);
        }
        unmakeMove(pos, m, u);
        if (stopped) break;

        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
            if (score > alpha) alpha = score;
        }
    }

    outScore = bestScore;
    if (!stopped && tt)
        tt->store(pos.key, bestMove, scoreToTT(bestScore, 0), depth, TT_EXACT);
    return bestMove;
}

std::vector<Move> Searcher::extractPV(Position start, Move first) const {
    std::vector<Move> pv;
    if (!first) return pv;
    Move m = first;
    for (int i = 0; i < 48 && m; ++i) {
        MoveList ml;
        generateMoves(start, ml, false);
        bool found = false;
        for (int j = 0; j < ml.count; ++j) {
            if (ml.moves[j] != m) continue;
            found = true;
            Undo u = makeMove(start, m);
            if (inCheck(start, start.side ^ 1)) {
                unmakeMove(start, m, u);
                return pv;
            }
            break;
        }
        if (!found) break;
        pv.push_back(m);
        if (!tt) break;
        TTEntry* e = tt->probe(start.key);
        m = e ? e->move : 0;
    }
    return pv;
}

void Searcher::printInfo(int depth, int score, Move best) {
    std::vector<Move> pv = extractPV(pos, best);
    if (pv.empty() && best) pv.push_back(best);

    std::ostringstream info;
    info << "info depth " << depth;
    info << " seldepth " << std::max(seldepth, depth);
    if (score > MATE_THRESHOLD) {
        int mate = (MATE - score + 1) / 2;
        info << " score mate " << std::max(1, mate);
    } else if (score < -MATE_THRESHOLD) {
        int plies = MATE + score;
        int mate = -((plies + 1) / 2);
        info << " score mate " << mate;
    } else {
        info << " score cp " << score;
    }
    long long ms = std::max<long long>(1, elapsedMs());
    info << " nodes " << nodes;
    info << " nps " << (long long)(nodes * 1000 / ms);
    info << " hashfull " << (tt ? tt->hashfull() : 0);
    info << " time " << ms;
    info << " pv";
    for (Move m : pv) info << " " << moveToUci(m);
    uciOut(info.str());
}

Move Searcher::search(Position rootPos, const SearchSettings& settings) {
    pos = rootPos;
    cfg = settings;
    maxDepth = std::max(1, std::min(settings.maxDepth, MAX_PLY - 2));
    timeSoft = settings.softMs;
    timeHard = std::max<long long>(1, settings.hardMs);
    timeLimited = settings.useTime;
    infiniteMode = settings.infinite;
    stopped = false;
    nodes = 0;
    seldepth = 0;
    completedDepth = 0;
    previousBest = 0;
    startTime = std::chrono::steady_clock::now();
    std::memset(killers, 0, sizeof(killers));
    for (int c = 0; c < 2; ++c)
        for (int f = 0; f < 64; ++f)
            for (int t = 0; t < 64; ++t) history[c][f][t] /= 8;

    if (tt) tt->newSearch();

    std::vector<Move> roots = legalMoves(pos);
    if (roots.empty()) {
        uciOut("info depth 0 score cp 0");
        return 0;
    }
    Move best = roots[0];

    for (int depth = 1; depth <= maxDepth; ++depth) {
        int score = 0;
        Move m = searchRoot(depth, score);
        if (stopped || (stopRequested && stopRequested->load(std::memory_order_relaxed))) {
            stopped = true;
            break;
        }
        if (!m) break;
        best = m;
        previousBest = m;
        completedDepth = depth;
        printInfo(depth, score, best);
        if (timeLimited && elapsedMs() >= timeSoft) break;
        if (timeLimited && elapsedMs() >= timeHard) break;
    }

    // In infinite mode the engine must wait for "stop" before answering.
    if (infiniteMode) {
        while (!(stopRequested && stopRequested->load(std::memory_order_relaxed)))
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    (void)cfg;
    return best;
}

// -----------------------------------------------------------------------------
// UCI driver
// -----------------------------------------------------------------------------
std::string trim(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) a++;
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string positionToFen(const Position& p) {
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int pc = p.board[r * 8 + f];
            if (!pc) {
                empty++;
                continue;
            }
            if (empty) {
                fen += char('0' + empty);
                empty = 0;
            }
            const char* white = " PNBRQK";
            const char* black = " pnbrqk";
            fen += (colorOf(pc) == WHITE) ? white[typeOf(pc)] : black[typeOf(pc)];
        }
        if (empty) fen += char('0' + empty);
        if (r > 0) fen += '/';
    }
    fen += (p.side == WHITE) ? " w " : " b ";
    std::string castle;
    if (p.castling & 1) castle += 'K';
    if (p.castling & 2) castle += 'Q';
    if (p.castling & 4) castle += 'k';
    if (p.castling & 8) castle += 'q';
    fen += castle.empty() ? "-" : castle;
    fen += " ";
    fen += (p.ep >= 0) ? squareName(p.ep) : "-";
    fen += " " + std::to_string(p.halfmove) + " " + std::to_string(p.fullmove);
    return fen;
}

struct GoParams {
    long long wtime = -1;
    long long btime = -1;
    long long winc = 0;
    long long binc = 0;
    long long movetime = -1;
    int movestogo = 0;
    int depth = 64;
    bool infinite = false;
    bool ponder = false;
};

class UCI {
public:
    UCI() {
        tt.resize(64);
        searcher.tt = &tt;
        searcher.stopRequested = &stopFlag;
        pos.setStart();
    }

    ~UCI() { stopAndJoin(); }

    void loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string trimmed = trim(line);
            if (trimmed.empty()) continue;

            if (trimmed == "quit") {
                stopAndJoin();
                break;
            }
            if (trimmed == "stop") {
                stopAndJoin();
                continue;
            }
            if (trimmed == "isready") {
                uciOut("readyok");
                continue;
            }
            if (trimmed == "uci") {
                cmdUci();
                continue;
            }
            if (trimmed == "ucinewgame") {
                stopAndJoin();
                pos.setStart();
                tt.clear();
                continue;
            }
            if (trimmed.rfind("position", 0) == 0) {
                stopAndJoin();
                cmdPosition(trimmed);
                continue;
            }
            if (trimmed.rfind("go", 0) == 0) {
                cmdGo(trimmed);
                continue;
            }
            if (trimmed.rfind("setoption", 0) == 0) {
                stopAndJoin();
                cmdSetOption(trimmed);
                continue;
            }
            if (trimmed.rfind("perft", 0) == 0) {
                stopAndJoin();
                cmdPerft(trimmed);
                continue;
            }
            if (trimmed == "d") {
                printBoard();
                continue;
            }
            if (trimmed == "eval") {
                int e = evaluate(pos);
                uciOut("info string static evaluation " + std::to_string(e) + " cp (side to move)");
                continue;
            }
            if (trimmed == "ponderhit" || trimmed == "debug on" || trimmed == "debug off") {
                continue;
            }
        }
        stopAndJoin();
    }

private:
    Position pos;
    TranspositionTable tt;
    Searcher searcher;
    std::thread worker;
    std::atomic<bool> stopFlag{ false };
    int moveOverhead = 30;

    void stopAndJoin() {
        stopFlag.store(true);
        if (worker.joinable()) worker.join();
        stopFlag.store(false);
    }

    void cmdUci() {
        uciOut("id name Aegis 1.0");
        uciOut("id author Aegis Project");
        uciOut("option name Hash type spin default 64 min 1 max 2048");
        uciOut("option name Clear Hash type button");
        uciOut("option name Move Overhead type spin default 30 min 0 max 5000");
        uciOut("uciok");
    }

    void cmdSetOption(const std::string& line) {
        std::size_t np = line.find("name ");
        std::size_t vp = line.find(" value ");
        if (np == std::string::npos) return;
        std::string name = (vp == std::string::npos)
            ? line.substr(np + 5)
            : line.substr(np + 5, vp - (np + 5));
        name = trim(name);
        std::string value = (vp == std::string::npos) ? "" : trim(line.substr(vp + 7));

        if (name == "Hash") {
            int mb = 64;
            try { mb = std::stoi(value); } catch (...) { mb = 64; }
            mb = std::max(1, std::min(2048, mb));
            tt.resize(mb);
        } else if (name == "Clear Hash") {
            tt.clear();
        } else if (name == "Move Overhead") {
            int v = 30;
            try { v = std::stoi(value); } catch (...) { v = 30; }
            moveOverhead = std::max(0, std::min(5000, v));
        }
    }

    void cmdPosition(const std::string& line) {
        std::size_t movesPos = line.find(" moves");
        std::string head = (movesPos == std::string::npos) ? line : line.substr(0, movesPos);
        std::istringstream hs(head);
        std::string token;
        hs >> token; // position
        if (!(hs >> token)) return;
        if (token == "startpos") {
            pos.setStart();
        } else if (token == "fen") {
            std::string f, fen;
            while (hs >> f) fen += f + " ";
            if (fen.empty() || !pos.setFen(fen)) pos.setStart();
        } else {
            return;
        }
        if (movesPos != std::string::npos) {
            std::istringstream ms(line.substr(movesPos + 6));
            std::string mv;
            while (ms >> mv) {
                if (!applyUciMove(pos, mv)) break;
            }
        }
    }

    void cmdGo(const std::string& line) {
        if (worker.joinable()) {
            stopFlag.store(true);
            worker.join();
        }
        stopFlag.store(false);

        GoParams gp;
        std::istringstream is(line);
        std::string token;
        is >> token; // go
        while (is >> token) {
            if (token == "wtime") is >> gp.wtime;
            else if (token == "btime") is >> gp.btime;
            else if (token == "winc") is >> gp.winc;
            else if (token == "binc") is >> gp.binc;
            else if (token == "movetime") is >> gp.movetime;
            else if (token == "movestogo") is >> gp.movestogo;
            else if (token == "depth") is >> gp.depth;
            else if (token == "infinite") gp.infinite = true;
            else if (token == "ponder") gp.ponder = true;
            else if (token == "perft") {
                int d = 5;
                is >> d;
                runPerft(pos, d);
                return;
            } else if (token == "nodes" || token == "mate") {
                long long ignored;
                is >> ignored;
            } else if (token == "searchmoves") {
                // Not required by the GUI protocols used here; remaining tokens are move names.
                std::string ignored;
                while (is >> ignored) { }
            }
        }

        if (gp.depth <= 0) gp.depth = 1;
        if (gp.depth > MAX_PLY - 2) gp.depth = MAX_PLY - 2;

        SearchSettings ss;
        ss.maxDepth = gp.depth;
        ss.infinite = gp.infinite;
        ss.moveOverhead = moveOverhead;

        long long overhead = std::max(0, moveOverhead);
        if (gp.movetime >= 0) {
            ss.useTime = true;
            ss.hardMs = std::max<long long>(1, gp.movetime - overhead);
            ss.softMs = ss.hardMs;
            ss.infinite = false;
        } else if (gp.infinite) {
            ss.useTime = false;
        } else {
            long long myTime = (pos.side == WHITE) ? gp.wtime : gp.btime;
            long long myInc = (pos.side == WHITE) ? gp.winc : gp.binc;
            if (myTime >= 0) {
                long long usable = std::max<long long>(1, myTime - overhead);
                int mtg = gp.movestogo > 0 ? gp.movestogo : 30;
                mtg = std::max(1, mtg);
                long long soft = usable / mtg + (myInc * 3) / 4;
                long long hard = std::max(soft, soft * 3);
                if (hard > usable) hard = usable;
                if (soft > hard) soft = hard;
                ss.useTime = true;
                ss.softMs = std::max<long long>(1, std::min(soft, hard));
                ss.hardMs = std::max<long long>(1, hard);
            } else if (gp.depth < MAX_PLY - 2) {
                ss.useTime = false;
            } else {
                ss.useTime = true;
                ss.softMs = 2000;
                ss.hardMs = 2000;
            }
        }

        Position p = pos;
        worker = std::thread([this, p, ss]() mutable {
            Move best = searcher.search(p, ss);
            uciOut("bestmove " + moveToUci(best));
        });
    }

    void cmdPerft(const std::string& line) {
        std::istringstream is(line);
        std::string token;
        int depth = 5;
        is >> token;
        if (is >> depth) { /* parsed */ }
        runPerft(pos, depth);
    }

    void runPerft(const Position& root, int depth) {
        if (depth < 0) depth = 0;
        Position p = root;
        auto start = std::chrono::steady_clock::now();
        uciOut("Perft " + std::to_string(depth));
        std::uint64_t total = 0;
        if (depth == 0) {
            total = 1;
        } else {
            std::vector<Move> roots = legalMoves(p);
            for (Move m : roots) {
                Undo u = makeMove(p, m);
                std::uint64_t c = perft(p, depth - 1);
                unmakeMove(p, m, u);
                total += c;
                uciOut(moveToUci(m) + ": " + std::to_string(c));
            }
        }
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start).count();
        if (ms < 1) ms = 1;
        uciOut("Nodes searched: " + std::to_string(total));
        uciOut("Time: " + std::to_string(ms) + " ms");
        uciOut("NPS: " + std::to_string((long long)(total * 1000 / ms)));
    }

    void printBoard() {
        std::ostringstream os;
        os << "  +-----------------+\n";
        for (int r = 7; r >= 0; --r) {
            os << (r + 1) << " | ";
            for (int f = 0; f < 8; ++f) {
                int pc = pos.board[r * 8 + f];
                if (!pc) {
                    os << ". ";
                } else {
                    const char* white = " PNBRQK";
                    const char* black = " pnbrqk";
                    os << ((colorOf(pc) == WHITE) ? white[typeOf(pc)] : black[typeOf(pc)]) << " ";
                }
            }
            os << "|\n";
        }
        os << "  +-----------------+\n";
        os << "    a b c d e f g h\n";
        os << "FEN: " << positionToFen(pos) << "\n";
        os << "Key: " << std::hex << pos.key << std::dec;
        uciOut(os.str());
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    initTables();
    UCI engine;
    engine.loop();
    return 0;
}
