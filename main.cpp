// ============================================================================
//  Aegis 2.0 — UCI chess engine (C++17)
//  Single file, no third-party libraries, native Chess960 (FRC).
//
//  Build:
//    g++ -O3 -march=native -flto -std=c++17 main.cpp -o aegis2
//
//  Quick test:
//    ./aegis2
//    position startpos
//    go depth 12
//    position startpos
//    go perft 5
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;

constexpr int WHITE = 0;
constexpr int BLACK = 1;
constexpr int NO_COLOR = 2;

constexpr int PAWN = 1;
constexpr int KNIGHT = 2;
constexpr int BISHOP = 3;
constexpr int ROOK = 4;
constexpr int QUEEN = 5;
constexpr int KING = 6;

constexpr int W_PAWN = 1;
constexpr int W_KNIGHT = 2;
constexpr int W_BISHOP = 3;
constexpr int W_ROOK = 4;
constexpr int W_QUEEN = 5;
constexpr int W_KING = 6;
constexpr int B_PAWN = 9;
constexpr int B_KNIGHT = 10;
constexpr int B_BISHOP = 11;
constexpr int B_ROOK = 12;
constexpr int B_QUEEN = 13;
constexpr int B_KING = 14;
constexpr int NO_PIECE = 0;

constexpr int MATE = 30000;
constexpr int MATE_IN_MAX = MATE - 256;
constexpr int MATE_INF = 32000;
constexpr int MAX_PLY = 128;

constexpr u64 RANK_1 = 0xFFULL;
constexpr u64 RANK_2 = 0xFFULL << 8;
constexpr u64 RANK_7 = 0xFFULL << 48;
constexpr u64 RANK_8 = 0xFFULL << 56;

constexpr int FLAG_NORMAL = 0;
constexpr int FLAG_DOUBLE = 1;
constexpr int FLAG_EP = 2;
constexpr int FLAG_CASTLE = 3;
constexpr int FLAG_PROMO = 4;

constexpr int TT_EXACT = 1;
constexpr int TT_LOWER = 2;
constexpr int TT_UPPER = 3;

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

inline int fileOf(int sq) { return sq & 7; }
inline int rankOf(int sq) { return sq >> 3; }
inline u64 bitOf(int sq) { return 1ULL << sq; }
inline int popcount(u64 b) { return __builtin_popcountll(b); }
inline int lsb(u64 b) { return __builtin_ctzll(b); }
inline int popLsb(u64& b) { int s = lsb(b); b &= b - 1; return s; }
inline int colorOf(int pc) { return pc < 8 ? WHITE : BLACK; }
inline int typeOf(int pc) { return pc & 7; }
inline int pieceOf(int c, int t) { return t + (c == WHITE ? 0 : 8); }
inline std::string squareName(int sq) {
    return std::string(1, char('a' + fileOf(sq))) + char('1' + rankOf(sq));
}
inline int manhattan(int a, int b) {
    return std::abs(fileOf(a) - fileOf(b)) + std::abs(rankOf(a) - rankOf(b));
}
inline int centerManhattan(int sq) {
    int r = rankOf(sq), f = fileOf(sq);
    return std::min(r, 7 - r) + std::min(f, 7 - f);
}

// ---------------------------------------------------------------------------
// Move encoding: 18 bits
//   0..5   from
//   6..11  to
//   12..14 promotion piece type (KNIGHT..QUEEN)
//   15..17 flag
// ---------------------------------------------------------------------------
struct Move {
    uint32_t data;
    Move() : data(0) {}
    Move(int from, int to, int promo = 0, int flag = 0)
        : data((uint32_t)(from | (to << 6) | (promo << 12) | (flag << 15))) {}
    int from() const { return (int)(data & 63u); }
    int to() const { return (int)((data >> 6) & 63u); }
    int promo() const { return (int)((data >> 12) & 7u); }
    int flag() const { return (int)((data >> 15) & 7u); }
    bool operator==(const Move& o) const { return data == o.data; }
    bool operator!=(const Move& o) const { return data != o.data; }
};

// ---------------------------------------------------------------------------
// Precomputed tables
// ---------------------------------------------------------------------------
u64 PawnAtt[2][64];
u64 PawnAttackers[2][64];
u64 KnightAtt[64];
u64 KingAtt[64];
u64 FileMask[8];
u64 PassedMask[2][64];
u64 AdjacentFiles[8];

u64 ZobristPiece[15][64];
u64 ZobristSide;
u64 ZobristCastle[2][2][8];
u64 ZobristEP[8];

static const int BISHOP_DIRS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
static const int ROOK_DIRS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

u64 sliderAttacks(int sq, u64 occ, bool bishop) {
    u64 att = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int d = 0; d < 4; d++) {
        int dr = bishop ? BISHOP_DIRS[d][0] : ROOK_DIRS[d][0];
        int df = bishop ? BISHOP_DIRS[d][1] : ROOK_DIRS[d][1];
        int rr = r + dr, ff = f + df;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            int t = rr * 8 + ff;
            att |= bitOf(t);
            if (occ & bitOf(t)) break;
            rr += dr;
            ff += df;
        }
    }
    return att;
}

u64 slidingMask(int sq, bool bishop) {
    u64 mask = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int d = 0; d < 4; d++) {
        int dr = bishop ? BISHOP_DIRS[d][0] : ROOK_DIRS[d][0];
        int df = bishop ? BISHOP_DIRS[d][1] : ROOK_DIRS[d][1];
        int rr = r + dr, ff = f + df;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            int nr = rr + dr, nf = ff + df;
            if (nr < 0 || nr > 7 || nf < 0 || nf > 7) break;
            mask |= bitOf(rr * 8 + ff);
            rr = nr;
            ff = nf;
        }
    }
    return mask;
}

struct Magic {
    u64 mask = 0;
    u64 magic = 0;
    u64* attacks = nullptr;
    int shift = 0;
};

static u64 RookTable[64][4096];
static u64 BishopTable[64][512];
static Magic RookMagics[64];
static Magic BishopMagics[64];

u64 rngState = 0x9e3779b97f4a7c15ULL;
inline u64 rng64() {
    rngState ^= rngState << 13;
    rngState ^= rngState >> 7;
    rngState ^= rngState << 17;
    return rngState;
}
inline u64 sparseMagic() { return rng64() & rng64() & rng64(); }

void initOneMagic(int sq, bool bishop) {
    u64 mask = slidingMask(sq, bishop);
    int bits = popcount(mask);
    int size = 1 << bits;
    std::vector<int> bitPos;
    bitPos.reserve(bits);
    for (int i = 0; i < 64; i++)
        if (mask & bitOf(i)) bitPos.push_back(i);

    std::vector<u64> occs(size), atts(size);
    for (int i = 0; i < size; i++) {
        u64 occ = 0;
        for (int j = 0; j < bits; j++)
            if (i & (1 << j)) occ |= bitOf(bitPos[j]);
        occs[i] = occ;
        atts[i] = sliderAttacks(sq, occ, bishop);
    }

    Magic& mag = bishop ? BishopMagics[sq] : RookMagics[sq];
    mag.mask = mask;
    mag.shift = 64 - bits;
    mag.attacks = bishop ? BishopTable[sq] : RookTable[sq];

    std::vector<u64> used(size, ~0ULL);
    for (int attempt = 0;; attempt++) {
        u64 magic = sparseMagic();
        if (attempt > 20000) magic = rng64(); // safety fallback
        std::fill(used.begin(), used.end(), ~0ULL);
        bool ok = true;
        for (int i = 0; i < size; i++) {
            u64 idx = ((occs[i] & mask) * magic) >> mag.shift;
            if (used[idx] == ~0ULL) used[idx] = atts[i];
            else if (used[idx] != atts[i]) { ok = false; break; }
        }
        if (!ok) continue;
        mag.magic = magic;
        for (int i = 0; i < size; i++) {
            u64 idx = ((occs[i] & mask) * magic) >> mag.shift;
            mag.attacks[idx] = atts[i];
        }
        return;
    }
}

void initMagics() {
    for (int sq = 0; sq < 64; sq++) {
        initOneMagic(sq, false);
        initOneMagic(sq, true);
    }
}

inline u64 magicAttacks(int sq, u64 occ, bool bishop) {
    const Magic& m = bishop ? BishopMagics[sq] : RookMagics[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}

// ---------------------------------------------------------------------------
// Zobrist
// ---------------------------------------------------------------------------
u64 splitmix64(u64& x) {
    u64 z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void initZobrist() {
    u64 s = 0x123456789abcdef0ULL;
    for (int pc = 0; pc < 15; pc++)
        for (int sq = 0; sq < 64; sq++)
            ZobristPiece[pc][sq] = splitmix64(s);
    ZobristSide = splitmix64(s);
    for (int c = 0; c < 2; c++)
        for (int side = 0; side < 2; side++)
            for (int f = 0; f < 8; f++)
                ZobristCastle[c][side][f] = splitmix64(s);
    for (int f = 0; f < 8; f++)
        ZobristEP[f] = splitmix64(s);
}

// ---------------------------------------------------------------------------
// Tapered evaluation tables (PeSTO-style, index 0 = a8)
// ---------------------------------------------------------------------------
static const int MG_VAL[7] = {0, 82, 337, 365, 477, 1025, 0};
static const int EG_VAL[7] = {0, 94, 281, 297, 512, 936, 0};
static const int PHASE_W[7] = {0, 0, 1, 1, 2, 4, 0};

static const int MG_PST[7][64] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,
     98,134,61,95,68,126,34,-11,
     -6,7,26,31,65,56,25,-20,
     -14,13,6,21,23,12,17,-23,
     -27,-2,-5,12,17,6,10,-25,
     -26,-4,-4,-10,3,3,33,-12,
     -35,-1,-20,-23,-15,24,38,-22,
     0,0,0,0,0,0,0,0},
    {-167,-89,-34,-49,61,-97,-15,-107,
     -73,-41,72,36,23,62,7,-17,
     -47,60,37,65,84,129,73,44,
     -9,17,19,53,37,69,18,22,
     -13,4,16,13,28,19,21,-8,
     -23,-9,12,10,19,17,25,-16,
     -29,-53,-12,-3,-1,18,-14,-19,
     -105,-21,-58,-33,-17,-28,-19,-23},
    {-29,4,-82,-37,-25,-42,7,-8,
     -26,16,-18,-13,30,59,18,-47,
     -16,37,43,40,35,50,37,-2,
     -4,5,19,50,37,37,7,-2,
     -6,13,13,26,34,12,10,4,
     0,15,15,15,14,27,18,10,
     4,15,16,0,7,21,33,1,
     -33,-3,-14,-21,-13,-12,-39,-21},
    {32,42,32,51,63,9,31,43,
     27,32,58,62,80,67,26,44,
     -5,19,26,36,17,45,61,16,
     -24,-11,7,26,24,35,-8,-20,
     -36,-26,-12,-1,9,-7,6,-23,
     -45,-25,-16,-17,3,0,-5,-33,
     -44,-16,-20,-9,-1,11,-6,-71,
     -19,-13,1,17,16,7,-37,-26},
    {-28,0,29,12,59,44,43,45,
     -24,-39,-5,1,-16,57,28,54,
     -13,17,7,8,29,56,47,57,
     -27,-27,-16,-16,-1,17,-2,1,
     -9,-26,-9,-10,-2,-4,3,-3,
     -14,2,-11,-2,-5,2,14,5,
     -35,-8,11,2,8,15,-3,1,
     -1,-18,-9,10,-15,-25,-31,-50},
    {-65,23,16,-15,-56,-34,2,13,
     29,-1,-20,-7,-8,-4,-38,-29,
     -9,24,2,-16,-20,6,22,-22,
     -17,-20,-12,-27,-30,-25,-14,-36,
     -49,-1,-27,-39,-46,-44,-33,-51,
     -14,-14,-22,-46,-44,-30,-15,-27,
     1,7,-8,-64,-43,-16,9,8,
     -15,36,12,-54,8,-28,24,14}
};

static const int EG_PST[7][64] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
     0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,
     178,173,158,134,147,132,165,187,
     94,100,85,67,56,53,82,84,
     32,24,13,5,-2,4,17,17,
     13,9,-3,-7,-7,-8,3,-1,
     4,7,-6,1,0,-5,-1,-8,
     13,8,8,10,13,0,2,-7,
     0,0,0,0,0,0,0,0},
    {-58,-38,-13,-28,-31,-27,-63,-99,
     -25,-8,-25,-2,-9,-25,-24,-52,
     -24,-20,10,9,-1,-9,-19,-41,
     -17,3,22,22,22,11,8,-18,
     -18,-6,16,25,16,17,4,-18,
     -23,-3,-1,15,10,-3,-20,-22,
     -42,-20,-10,-5,-2,-20,-23,-44,
     -29,-51,-23,-15,-22,-18,-50,-64},
    {-14,-21,-11,-8,-7,-9,-17,-24,
     -8,-4,7,-12,-3,-13,-4,-14,
     2,-8,0,-1,-2,6,0,4,
     -3,9,12,9,14,10,3,2,
     -6,3,13,19,7,10,-3,-9,
     -12,-3,8,10,13,3,-7,-15,
     -14,-18,-7,-1,4,-9,-15,-27,
     -23,-9,-23,-5,-9,-16,-5,-17},
    {13,10,18,15,12,12,8,5,
     11,13,13,11,-3,3,8,3,
     7,7,7,5,4,-3,-5,-3,
     4,3,13,1,2,1,-1,2,
     3,5,8,4,-5,-6,-8,-11,
     -4,0,-5,-1,-7,-12,-8,-16,
     -6,-6,0,2,-9,-9,-11,-3,
     -9,2,3,-1,-5,-13,4,-20},
    {-9,22,22,27,27,19,10,20,
     -17,20,32,41,58,25,30,0,
     -20,6,9,49,47,35,19,9,
     3,22,24,45,57,40,57,36,
     -18,28,19,47,31,34,39,23,
     -16,-27,15,6,9,17,10,5,
     -22,-23,-30,-16,-16,-23,-36,-32,
     -33,-28,-22,-43,-5,-32,-20,-41},
    {-74,-35,-18,-18,-11,15,4,-17,
     -12,17,14,17,17,38,23,11,
     10,17,23,15,20,45,44,13,
     -8,22,24,27,26,33,26,3,
     -18,-4,21,24,27,23,9,-11,
     -19,-3,11,21,23,16,7,-9,
     -27,-11,4,13,14,4,-5,-17,
     -53,-34,-21,-11,-28,-14,-24,-43}
};

// ---------------------------------------------------------------------------
// Position
// ---------------------------------------------------------------------------
struct Position {
    int sideToMove;
    int board[64];
    u64 pieces[15];
    u64 colorBB[2];
    u64 typeBB[7];
    u64 occ;
    int kingSq[2];
    int rookFiles[2][2];
    int ep;
    int rule50;
    int fullmove;
    u64 key;
};

inline void clearPosition(Position& p) {
    std::memset(&p, 0, sizeof(p));
    p.sideToMove = WHITE;
    p.kingSq[0] = p.kingSq[1] = -1;
    p.ep = -1;
    p.fullmove = 1;
    std::fill(&p.rookFiles[0][0], &p.rookFiles[0][0] + 4, -1);
    p.key = 0;
}

inline void putPiece(Position& p, int sq, int pc) {
    int c = colorOf(pc), t = typeOf(pc);
    u64 b = bitOf(sq);
    p.board[sq] = pc;
    p.pieces[pc] |= b;
    p.colorBB[c] |= b;
    p.typeBB[t] |= b;
    p.occ |= b;
    if (t == KING) p.kingSq[c] = sq;
    p.key ^= ZobristPiece[pc][sq];
}

inline void removePiece(Position& p, int sq) {
    int pc = p.board[sq];
    if (!pc) return;
    int c = colorOf(pc), t = typeOf(pc);
    u64 b = bitOf(sq);
    p.board[sq] = 0;
    p.pieces[pc] &= ~b;
    p.colorBB[c] &= ~b;
    p.typeBB[t] &= ~b;
    p.occ &= ~b;
    if (t == KING) p.kingSq[c] = -1;
    p.key ^= ZobristPiece[pc][sq];
}

inline void clearCastle(Position& p, int c, int side) {
    int f = p.rookFiles[c][side];
    if (f >= 0) {
        p.key ^= ZobristCastle[c][side][f];
        p.rookFiles[c][side] = -1;
    }
}

inline void setCastle(Position& p, int c, int side, int file) {
    p.rookFiles[c][side] = file;
    p.key ^= ZobristCastle[c][side][file];
}

inline u64 computeKey(const Position& p) {
    u64 k = 0;
    for (int sq = 0; sq < 64; sq++)
        if (p.board[sq]) k ^= ZobristPiece[p.board[sq]][sq];
    if (p.sideToMove == BLACK) k ^= ZobristSide;
    if (p.ep >= 0) k ^= ZobristEP[fileOf(p.ep)];
    for (int c = 0; c < 2; c++)
        for (int side = 0; side < 2; side++)
            if (p.rookFiles[c][side] >= 0)
                k ^= ZobristCastle[c][side][p.rookFiles[c][side]];
    return k;
}

// ---------------------------------------------------------------------------
// Attack detection
// ---------------------------------------------------------------------------
inline bool attacked(const Position& p, int sq, int by) {
    if (PawnAttackers[by][sq] & p.pieces[pieceOf(by, PAWN)]) return true;
    if (KnightAtt[sq] & p.pieces[pieceOf(by, KNIGHT)]) return true;
    if (KingAtt[sq] & p.pieces[pieceOf(by, KING)]) return true;
    u64 bq = p.pieces[pieceOf(by, BISHOP)] | p.pieces[pieceOf(by, QUEEN)];
    if (magicAttacks(sq, p.occ, true) & bq) return true;
    u64 rq = p.pieces[pieceOf(by, ROOK)] | p.pieces[pieceOf(by, QUEEN)];
    if (magicAttacks(sq, p.occ, false) & rq) return true;
    return false;
}

u64 attackersTo(const Position& p, int sq, u64 occ) {
    u64 att = 0;
    att |= PawnAttackers[WHITE][sq] & p.pieces[W_PAWN];
    att |= PawnAttackers[BLACK][sq] & p.pieces[B_PAWN];
    att |= KnightAtt[sq] & (p.pieces[W_KNIGHT] | p.pieces[B_KNIGHT]);
    att |= KingAtt[sq] & (p.pieces[W_KING] | p.pieces[B_KING]);
    att |= magicAttacks(sq, occ, true) &
           (p.pieces[W_BISHOP] | p.pieces[B_BISHOP] | p.pieces[W_QUEEN] | p.pieces[B_QUEEN]);
    att |= magicAttacks(sq, occ, false) &
           (p.pieces[W_ROOK] | p.pieces[B_ROOK] | p.pieces[W_QUEEN] | p.pieces[B_QUEEN]);
    return att;
}

// ---------------------------------------------------------------------------
// Move generation
// ---------------------------------------------------------------------------
void generateMoves(const Position& p, std::vector<Move>& moves, bool capturesOnly = false) {
    int us = p.sideToMove;
    int them = us ^ 1;
    u64 own = p.colorBB[us];
    u64 enemy = p.colorBB[them];
    u64 occ = p.occ;
    u64 empty = ~occ;

    // Pawns
    u64 pawns = p.pieces[pieceOf(us, PAWN)];
    if (us == WHITE) {
        u64 push1 = (pawns << 8) & empty;
        u64 prom = push1 & RANK_8;
        while (prom) {
            int to = popLsb(prom);
            int from = to - 8;
            for (int pr = QUEEN; pr >= KNIGHT; pr--)
                moves.emplace_back(from, to, pr, FLAG_PROMO);
        }
        u64 quiet = push1 & ~RANK_8;
        if (!capturesOnly) {
            while (quiet) {
                int to = popLsb(quiet);
                moves.emplace_back(to - 8, to);
            }
        }
        if (!capturesOnly) {
            u64 dbl = ((pawns & RANK_2) << 8) & empty;
            dbl = (dbl << 8) & empty;
            while (dbl) {
                int to = popLsb(dbl);
                moves.emplace_back(to - 16, to, 0, FLAG_DOUBLE);
            }
        }
        u64 b = pawns;
        while (b) {
            int from = popLsb(b);
            u64 att = PawnAtt[WHITE][from] & enemy;
            while (att) {
                int to = popLsb(att);
                if (rankOf(to) == 7) {
                    for (int pr = QUEEN; pr >= KNIGHT; pr--)
                        moves.emplace_back(from, to, pr, FLAG_PROMO);
                } else {
                    moves.emplace_back(from, to);
                }
            }
        }
        if (p.ep >= 0) {
            u64 epPawns = pawns & PawnAttackers[WHITE][p.ep];
            while (epPawns) {
                int from = popLsb(epPawns);
                moves.emplace_back(from, p.ep, 0, FLAG_EP);
            }
        }
    } else {
        u64 push1 = (pawns >> 8) & empty;
        u64 prom = push1 & RANK_1;
        while (prom) {
            int to = popLsb(prom);
            int from = to + 8;
            for (int pr = QUEEN; pr >= KNIGHT; pr--)
                moves.emplace_back(from, to, pr, FLAG_PROMO);
        }
        u64 quiet = push1 & ~RANK_1;
        if (!capturesOnly) {
            while (quiet) {
                int to = popLsb(quiet);
                moves.emplace_back(to + 8, to);
            }
        }
        if (!capturesOnly) {
            u64 dbl = ((pawns & RANK_7) >> 8) & empty;
            dbl = (dbl >> 8) & empty;
            while (dbl) {
                int to = popLsb(dbl);
                moves.emplace_back(to + 16, to, 0, FLAG_DOUBLE);
            }
        }
        u64 b = pawns;
        while (b) {
            int from = popLsb(b);
            u64 att = PawnAtt[BLACK][from] & enemy;
            while (att) {
                int to = popLsb(att);
                if (rankOf(to) == 0) {
                    for (int pr = QUEEN; pr >= KNIGHT; pr--)
                        moves.emplace_back(from, to, pr, FLAG_PROMO);
                } else {
                    moves.emplace_back(from, to);
                }
            }
        }
        if (p.ep >= 0) {
            u64 epPawns = pawns & PawnAttackers[BLACK][p.ep];
            while (epPawns) {
                int from = popLsb(epPawns);
                moves.emplace_back(from, p.ep, 0, FLAG_EP);
            }
        }
    }

    // Knights
    u64 kn = p.pieces[pieceOf(us, KNIGHT)];
    while (kn) {
        int from = popLsb(kn);
        u64 att = KnightAtt[from] & ~own;
        if (capturesOnly) att &= enemy;
        while (att) moves.emplace_back(from, popLsb(att));
    }

    // Sliding pieces
    for (int t = BISHOP; t <= QUEEN; t++) {
        u64 b = p.pieces[pieceOf(us, t)];
        while (b) {
            int from = popLsb(b);
            u64 att;
            if (t == BISHOP) att = magicAttacks(from, occ, true);
            else if (t == ROOK) att = magicAttacks(from, occ, false);
            else att = magicAttacks(from, occ, false) | magicAttacks(from, occ, true);
            att &= ~own;
            if (capturesOnly) att &= enemy;
            while (att) moves.emplace_back(from, popLsb(att));
        }
    }

    // King
    {
        int from = p.kingSq[us];
        if (from >= 0) {
            u64 att = KingAtt[from] & ~own;
            if (capturesOnly) att &= enemy;
            while (att) moves.emplace_back(from, popLsb(att));
        }
    }

    // Castling (king -> rook, native Chess960 representation)
    if (!capturesOnly) {
        int kingSq = p.kingSq[us];
        int homeRank = (us == WHITE) ? 0 : 7;
        if (kingSq >= 0 && rankOf(kingSq) == homeRank &&
            !attacked(p, kingSq, them)) {
            for (int side = 0; side < 2; side++) {
                int rf = p.rookFiles[us][side];
                if (rf < 0) continue;
                int rookSq = homeRank * 8 + rf;
                if (p.board[rookSq] != pieceOf(us, ROOK)) continue;
                int kf = fileOf(kingSq);
                int kingDestFile = (side == 1) ? 6 : 2;
                int rookDestFile = (side == 1) ? 5 : 3;
                if (kingDestFile == kf && rookDestFile == rf) continue;
                bool ok = true;
                int kmin = std::min(kf, kingDestFile);
                int kmax = std::max(kf, kingDestFile);
                for (int f = kmin; f <= kmax; f++) {
                    int s = homeRank * 8 + f;
                    if (s != kingSq && s != rookSq && p.board[s]) { ok = false; break; }
                }
                if (!ok) continue;
                int rmin = std::min(rf, rookDestFile);
                int rmax = std::max(rf, rookDestFile);
                for (int f = rmin; f <= rmax; f++) {
                    int s = homeRank * 8 + f;
                    if (s != kingSq && s != rookSq && p.board[s]) { ok = false; break; }
                }
                if (!ok) continue;
                for (int f = kmin; f <= kmax; f++) {
                    if (attacked(p, homeRank * 8 + f, them)) { ok = false; break; }
                }
                if (!ok) continue;
                moves.emplace_back(kingSq, rookSq, 0, FLAG_CASTLE);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Make / unmake
// ---------------------------------------------------------------------------
struct Undo {
    Move move;
    int captured;
    int capSq;
    int ep;
    int rule50;
    int fullmove;
    u64 key;
    int rookFiles[2][2];
};

void makeMove(Position& p, Move m, Undo& u) {
    u.move = m;
    u.ep = p.ep;
    u.rule50 = p.rule50;
    u.fullmove = p.fullmove;
    u.key = p.key;
    std::copy(&p.rookFiles[0][0], &p.rookFiles[0][0] + 4, &u.rookFiles[0][0]);
    u.captured = 0;
    u.capSq = -1;

    int from = m.from();
    int to = m.to();
    int us = p.sideToMove;
    int them = us ^ 1;
    int pc = p.board[from];
    int movedType = typeOf(pc);
    int flag = m.flag();

    if (p.ep >= 0) p.key ^= ZobristEP[fileOf(p.ep)];
    p.ep = -1;

    if (flag == FLAG_EP) {
        int capSq = to + (us == WHITE ? -8 : 8);
        u.capSq = capSq;
        u.captured = p.board[capSq];
        removePiece(p, capSq);
    } else if (flag != FLAG_CASTLE && p.board[to]) {
        u.capSq = to;
        u.captured = p.board[to];
        removePiece(p, to);
    }

    if (typeOf(pc) == KING) {
        clearCastle(p, us, 0);
        clearCastle(p, us, 1);
    } else if (typeOf(pc) == ROOK) {
        int homeRank = (us == WHITE) ? 0 : 7;
        if (rankOf(from) == homeRank) {
            if (p.rookFiles[us][0] == fileOf(from)) clearCastle(p, us, 0);
            if (p.rookFiles[us][1] == fileOf(from)) clearCastle(p, us, 1);
        }
    }

    if (u.captured) {
        int homeRank = (them == WHITE) ? 0 : 7;
        if (typeOf(u.captured) == ROOK && rankOf(u.capSq) == homeRank) {
            if (p.rookFiles[them][0] == fileOf(u.capSq)) clearCastle(p, them, 0);
            if (p.rookFiles[them][1] == fileOf(u.capSq)) clearCastle(p, them, 1);
        }
    }

    if (flag == FLAG_CASTLE) {
        int rookSq = to;
        int kingFrom = from;
        int homeRank = rankOf(kingFrom);
        int kf = fileOf(kingFrom);
        int rf = fileOf(rookSq);
        int side = (rf > kf) ? 1 : 0;
        int kingDest = homeRank * 8 + (side == 1 ? 6 : 2);
        int rookDest = homeRank * 8 + (side == 1 ? 5 : 3);
        int kingPc = p.board[kingFrom];
        int rookPc = p.board[rookSq];
        removePiece(p, kingFrom);
        removePiece(p, rookSq);
        putPiece(p, kingDest, kingPc);
        putPiece(p, rookDest, rookPc);
    } else {
        removePiece(p, from);
        if (m.promo()) pc = pieceOf(us, m.promo());
        putPiece(p, to, pc);
        if (flag == FLAG_DOUBLE)
            p.ep = (from + to) / 2;
    }

    if (movedType == PAWN || u.captured) p.rule50 = 0;
    else ++p.rule50;

    p.sideToMove = them;
    p.key ^= ZobristSide;
    if (p.ep >= 0) p.key ^= ZobristEP[fileOf(p.ep)];
    if (us == BLACK) ++p.fullmove;
}

void unmakeMove(Position& p, const Undo& u) {
    Move m = u.move;
    int from = m.from();
    int to = m.to();
    int us = p.sideToMove ^ 1;
    int flag = m.flag();

    if (flag == FLAG_CASTLE) {
        int homeRank = rankOf(from);
        int kf = fileOf(from);
        int rf = fileOf(to);
        int side = (rf > kf) ? 1 : 0;
        int kingDest = homeRank * 8 + (side == 1 ? 6 : 2);
        int rookDest = homeRank * 8 + (side == 1 ? 5 : 3);
        int kingPc = p.board[kingDest];
        int rookPc = p.board[rookDest];
        removePiece(p, kingDest);
        removePiece(p, rookDest);
        putPiece(p, from, kingPc);
        putPiece(p, to, rookPc);
    } else {
        int movedPc = p.board[to];
        removePiece(p, to);
        int origPc = movedPc;
        if (m.flag() == FLAG_EP || m.promo())
            origPc = pieceOf(us, PAWN);
        putPiece(p, from, origPc);
        if (u.captured) putPiece(p, u.capSq, u.captured);
    }

    p.ep = u.ep;
    p.rule50 = u.rule50;
    p.fullmove = u.fullmove;
    std::copy(&u.rookFiles[0][0], &u.rookFiles[0][0] + 4, &p.rookFiles[0][0]);
    p.key = u.key;
    p.sideToMove = us;
}

struct NullUndo { u64 key; int ep; int rule50; };

inline void makeNull(Position& p, NullUndo& u) {
    u.key = p.key;
    u.ep = p.ep;
    u.rule50 = p.rule50;
    if (p.ep >= 0) p.key ^= ZobristEP[fileOf(p.ep)];
    p.ep = -1;
    p.sideToMove ^= 1;
    p.key ^= ZobristSide;
    ++p.rule50;
}

inline void unmakeNull(Position& p, const NullUndo& u) {
    p.sideToMove ^= 1;
    p.key = u.key;
    p.ep = u.ep;
    p.rule50 = u.rule50;
}

// ---------------------------------------------------------------------------
// FEN / X-FEN / Shredder-FEN
// ---------------------------------------------------------------------------
bool setFen(Position& p, const std::string& fen) {
    clearPosition(p);
    std::istringstream ss(fen);
    std::string boardPart, sidePart, castlePart, epPart;
    int half = 0, full = 1;
    ss >> boardPart >> sidePart >> castlePart >> epPart >> half >> full;
    if (boardPart.empty()) return false;

    int rank = 7, file = 0;
    for (char ch : boardPart) {
        if (ch == '/') {
            --rank;
            file = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch))) {
            file += ch - '0';
        } else {
            if (rank < 0 || rank > 7 || file < 0 || file > 7) return false;
            int type = 0;
            switch (std::tolower(static_cast<unsigned char>(ch))) {
                case 'p': type = PAWN; break;
                case 'n': type = KNIGHT; break;
                case 'b': type = BISHOP; break;
                case 'r': type = ROOK; break;
                case 'q': type = QUEEN; break;
                case 'k': type = KING; break;
                default: return false;
            }
            int c = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
            putPiece(p, rank * 8 + file, pieceOf(c, type));
            ++file;
        }
    }

    p.sideToMove = (sidePart == "b") ? BLACK : WHITE;
    int wk = p.kingSq[WHITE];
    int bk = p.kingSq[BLACK];

    for (char ch : castlePart) {
        if (ch == '-') continue;
        if (ch == 'K' || ch == 'Q') {
            if (wk < 0) continue;
            int kf = fileOf(wk);
            int best = -1;
            for (int f = 0; f < 8; f++) {
                if (p.board[f] != W_ROOK) continue;
                if (ch == 'K' && f > kf) { if (best < 0 || f > best) best = f; }
                if (ch == 'Q' && f < kf) { if (best < 0 || f < best) best = f; }
            }
            if (best >= 0) setCastle(p, WHITE, best > kf ? 1 : 0, best);
        } else if (ch == 'k' || ch == 'q') {
            if (bk < 0) continue;
            int kf = fileOf(bk);
            int best = -1;
            for (int f = 0; f < 8; f++) {
                if (p.board[56 + f] != B_ROOK) continue;
                if (ch == 'k' && f > kf) { if (best < 0 || f > best) best = f; }
                if (ch == 'q' && f < kf) { if (best < 0 || f < best) best = f; }
            }
            if (best >= 0) setCastle(p, BLACK, best > kf ? 1 : 0, best);
        } else if (ch >= 'A' && ch <= 'H') {
            if (wk < 0) continue;
            int f = ch - 'A';
            if (p.board[f] == W_ROOK)
                setCastle(p, WHITE, f > fileOf(wk) ? 1 : 0, f);
        } else if (ch >= 'a' && ch <= 'h') {
            if (bk < 0) continue;
            int f = ch - 'a';
            if (p.board[56 + f] == B_ROOK)
                setCastle(p, BLACK, f > fileOf(bk) ? 1 : 0, f);
        }
    }

    if (epPart != "-" && epPart.size() >= 2) {
        int f = epPart[0] - 'a';
        int r = epPart[1] - '1';
        if (f >= 0 && f < 8 && r >= 0 && r < 8) p.ep = r * 8 + f;
    }
    p.rule50 = half;
    p.fullmove = full > 0 ? full : 1;
    p.key = computeKey(p);
    return true;
}

static const char PROMO_CHAR[7] = {0, 0, 'n', 'b', 'r', 'q', 0};

std::string moveToUci(Move m, bool frc) {
    int from = m.from();
    int to = m.to();
    if (m.flag() == FLAG_CASTLE && !frc) {
        int side = (fileOf(to) > fileOf(from)) ? 1 : 0;
        to = rankOf(from) * 8 + (side == 1 ? 6 : 2);
    }
    std::string s;
    s += char('a' + fileOf(from));
    s += char('1' + rankOf(from));
    s += char('a' + fileOf(to));
    s += char('1' + rankOf(to));
    if (m.promo()) s += PROMO_CHAR[m.promo()];
    return s;
}

Move parseMove(Position& p, const std::string& token) {
    std::vector<Move> moves;
    generateMoves(p, moves, false);
    for (Move m : moves) {
        if (moveToUci(m, true) == token || moveToUci(m, false) == token) {
            Undo u;
            makeMove(p, m, u);
            bool legal = !attacked(p, p.kingSq[p.sideToMove ^ 1], p.sideToMove);
            unmakeMove(p, u);
            if (legal) return m;
        }
    }
    return Move();
}

// ---------------------------------------------------------------------------
// Static Exchange Evaluation
// ---------------------------------------------------------------------------
static const int SEE_VALUE[7] = {0, 100, 320, 330, 500, 900, 20000};

int see(const Position& p, Move m) {
    int from = m.from();
    int to = m.to();
    int side = p.sideToMove;
    int captured = (m.flag() == FLAG_EP) ? PAWN : typeOf(p.board[to]);
    int nextVictim = m.promo() ? QUEEN : typeOf(p.board[from]);

    u64 occ = p.occ;
    occ &= ~bitOf(from);
    if (m.flag() == FLAG_EP) {
        int capSq = to + (side == WHITE ? -8 : 8);
        occ &= ~bitOf(capSq);
    } else {
        occ &= ~bitOf(to);
    }

    int gain[32];
    gain[0] = SEE_VALUE[captured];
    int d = 0;
    u64 attackers = attackersTo(p, to, occ);
    attackers &= ~bitOf(from);

    while (d < 30) {
        u64 sideAtt = attackers & p.colorBB[side];
        if (!sideAtt) break;
        int attSq = -1, attType = KING + 1;
        for (int t = PAWN; t <= KING; t++) {
            u64 b = sideAtt & p.pieces[pieceOf(side, t)];
            if (b) { attType = t; attSq = lsb(b); break; }
        }
        if (attSq < 0) break;
        ++d;
        gain[d] = SEE_VALUE[nextVictim] - gain[d - 1];
        occ &= ~bitOf(attSq);
        nextVictim = attType;
        attackers = attackersTo(p, to, occ);
        attackers &= ~bitOf(attSq);
        side ^= 1;
    }
    while (d > 0) {
        --d;
        gain[d] = -std::max(-gain[d], gain[d + 1]);
    }
    return gain[0];
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------
static const int MOB_BASE[7] = {0, 0, 4, 6, 7, 10, 0};
static const int MOB_MG[7] = {0, 0, 5, 4, 2, 1, 0};
static const int MOB_EG[7] = {0, 0, 3, 3, 2, 1, 0};
static const int KING_ATT_W[7] = {0, 2, 2, 3, 5, 7, 0};
static const int PASSED_BONUS[8] = {0, 5, 12, 22, 38, 65, 110, 0};

int evaluate(const Position& p) {
    int mg[2] = {0, 0};
    int eg[2] = {0, 0};
    int phase = 0;
    int bishops[2] = {0, 0};
    u64 pawns[2] = {0, 0};

    for (int c = 0; c < 2; c++) {
        pawns[c] = p.pieces[pieceOf(c, PAWN)];
        bishops[c] = popcount(p.pieces[pieceOf(c, BISHOP)]);
        if (bishops[c] >= 2) { mg[c] += 25; eg[c] += 45; }
        for (int t = PAWN; t <= KING; t++) {
            u64 b = p.pieces[pieceOf(c, t)];
            while (b) {
                int sq = popLsb(b);
                int idx = (c == WHITE) ? (sq ^ 56) : sq;
                if (t == KING) {
                    mg[c] += MG_PST[t][idx];
                    eg[c] += EG_PST[t][idx];
                } else {
                    mg[c] += MG_VAL[t] + MG_PST[t][idx];
                    eg[c] += EG_VAL[t] + EG_PST[t][idx];
                    phase += PHASE_W[t];
                }
            }
        }
    }

    // Mobility
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        u64 own = p.colorBB[c];
        u64 pawnAtt = 0;
        u64 pb = p.pieces[pieceOf(them, PAWN)];
        while (pb) pawnAtt |= PawnAtt[them][popLsb(pb)];
        for (int t = KNIGHT; t <= QUEEN; t++) {
            u64 b = p.pieces[pieceOf(c, t)];
            while (b) {
                int sq = popLsb(b);
                u64 att;
                if (t == KNIGHT) att = KnightAtt[sq];
                else if (t == BISHOP) att = magicAttacks(sq, p.occ, true);
                else if (t == ROOK) att = magicAttacks(sq, p.occ, false);
                else att = magicAttacks(sq, p.occ, false) | magicAttacks(sq, p.occ, true);
                int mob = popcount(att & ~own & ~pawnAtt);
                mg[c] += (mob - MOB_BASE[t]) * MOB_MG[t];
                eg[c] += (mob - MOB_BASE[t]) * MOB_EG[t];
            }
        }
    }

    // Pawn structure
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        u64 pwn = pawns[c];
        for (int f = 0; f < 8; f++) {
            int n = popcount(pwn & FileMask[f]);
            if (n > 1) { mg[c] -= 10 * (n - 1); eg[c] -= 15 * (n - 1); }
        }
        u64 b = pwn;
        while (b) {
            int sq = popLsb(b);
            int f = fileOf(sq);
            int r = rankOf(sq);
            if ((pwn & AdjacentFiles[f]) == 0) { mg[c] -= 14; eg[c] -= 10; }
            int dir = (c == WHITE) ? 1 : -1;
            int stop = sq + dir * 8;
            bool defended = (stop >= 0 && stop < 64) && (pwn & PawnAttackers[c][stop]);
            bool support = false;
            for (int df = -1; df <= 1; df += 2) {
                int ff = f + df;
                if (ff < 0 || ff > 7) continue;
                for (int rr = r + dir; rr >= 0 && rr < 8; rr += dir) {
                    if (pwn & bitOf(rr * 8 + ff)) { support = true; break; }
                }
            }
            if (!defended && !support) { mg[c] -= 8; eg[c] -= 6; }
            if ((pawns[them] & PassedMask[c][sq]) == 0) {
                int rel = (c == WHITE) ? r : 7 - r;
                int bonus = PASSED_BONUS[rel];
                if (pwn & PawnAttackers[c][sq]) bonus += 15;
                bool connected = (f > 0 && (pwn & bitOf(sq - 1))) ||
                                 (f < 7 && (pwn & bitOf(sq + 1)));
                if (connected) bonus += 10;
                mg[c] += bonus / 2;
                eg[c] += bonus;
                if (phase < 14) {
                    int ksq = p.kingSq[them];
                    if (ksq >= 0) eg[c] += (7 - manhattan(ksq, sq)) * 2;
                    int ok = p.kingSq[c];
                    if (ok >= 0) eg[c] -= manhattan(ok, sq);
                }
            }
        }
    }

    // Rooks
    for (int c = 0; c < 2; c++) {
        u64 rooks = p.pieces[pieceOf(c, ROOK)];
        while (rooks) {
            int sq = popLsb(rooks);
            int f = fileOf(sq);
            if (!((pawns[0] | pawns[1]) & FileMask[f])) { mg[c] += 20; eg[c] += 10; }
            else if (!(pawns[c] & FileMask[f])) { mg[c] += 10; eg[c] += 5; }
            if (rankOf(sq) == (c == WHITE ? 6 : 1)) { mg[c] += 20; eg[c] += 30; }
        }
    }

    // King safety
    for (int c = 0; c < 2; c++) {
        int ksq = p.kingSq[c];
        if (ksq < 0) continue;
        int them = c ^ 1;
        u64 zone = KingAtt[ksq] | bitOf(ksq);
        int units = 0;
        for (int t = KNIGHT; t <= QUEEN; t++) {
            u64 b = p.pieces[pieceOf(them, t)];
            while (b) {
                int sq = popLsb(b);
                u64 att;
                if (t == KNIGHT) att = KnightAtt[sq];
                else if (t == BISHOP) att = magicAttacks(sq, p.occ, true);
                else if (t == ROOK) att = magicAttacks(sq, p.occ, false);
                else att = magicAttacks(sq, p.occ, false) | magicAttacks(sq, p.occ, true);
                int n = popcount(att & zone);
                if (n) units += KING_ATT_W[t] * n;
            }
        }
        int shield = 0;
        if ((c == WHITE && rankOf(ksq) <= 1) || (c == BLACK && rankOf(ksq) >= 6)) {
            for (int df = -1; df <= 1; df++) {
                int f = fileOf(ksq) + df;
                if (f < 0 || f > 7) continue;
                bool found = false;
                int r1 = rankOf(ksq) + (c == WHITE ? 1 : -1);
                int r2 = rankOf(ksq) + (c == WHITE ? 2 : -2);
                if (r1 >= 0 && r1 < 8 && (pawns[c] & bitOf(r1 * 8 + f))) found = true;
                else if (r2 >= 0 && r2 < 8 && (pawns[c] & bitOf(r2 * 8 + f))) found = true;
                shield += found ? 2 : -2;
            }
        }
        int openPenalty = 0;
        for (int df = -1; df <= 1; df++) {
            int f = fileOf(ksq) + df;
            if (f < 0 || f > 7) continue;
            if (!(pawns[c] & FileMask[f])) {
                openPenalty += (!(pawns[them] & FileMask[f])) ? 15 : 8;
            }
        }
        int danger = units + openPenalty * 2 - shield * 10;
        if (danger > 0) {
            int penalty = std::min(600, danger * danger / 3);
            if (phase < 10) penalty = penalty * 2 / 5;
            mg[c] -= penalty;
        }
    }

    // Mop-up
    int mat[2] = {mg[0] + eg[0], mg[1] + eg[1]};
    int diff = mat[0] - mat[1];
    if (pawns[0] == 0 && pawns[1] == 0 && std::abs(diff) > 300) {
        int winner = (diff > 0) ? WHITE : BLACK;
        int loser = winner ^ 1;
        int lk = p.kingSq[loser];
        int wk = p.kingSq[winner];
        if (lk >= 0 && wk >= 0) {
            int cmd = centerManhattan(lk);
            int md = manhattan(wk, lk);
            int bonus = (int)((4.7 * cmd + 1.6 * (14 - md)) *
                              (std::min(20, std::abs(diff)) / 10.0));
            eg[winner] += bonus;
        }
    }

    mg[p.sideToMove] += 14;
    eg[p.sideToMove] += 8;
    int mgScore = mg[WHITE] - mg[BLACK];
    int egScore = eg[WHITE] - eg[BLACK];
    phase = std::min(24, phase);
    int score = (mgScore * phase + egScore * (24 - phase)) / 24;
    return (p.sideToMove == WHITE) ? score : -score;
}

// ---------------------------------------------------------------------------
// Globals, TT, search
// ---------------------------------------------------------------------------
Position pos;
bool use960 = false;
std::atomic<bool> stopped{false};
std::atomic<int> searchId{0};
std::chrono::steady_clock::time_point startTime;
int softLimitMs = 0;
int hardLimitMs = 0;
u64 nodes = 0;
std::vector<u64> gameKeys;

struct TTEntry {
    u64 key = 0;
    Move move;
    int16_t score = 0;
    int8_t depth = 0;
    uint8_t bound = 0;
    uint8_t gen = 0;
};

std::vector<TTEntry> TT;
size_t ttMask = 0;
int ttGeneration = 0;
size_t ttFill = 0;

void resizeTT(int mb) {
    if (mb < 1) mb = 1;
    if (mb > 2048) mb = 2048;
    size_t slots = ((size_t)mb * 1024 * 1024) / (2 * sizeof(TTEntry));
    if (slots < 1024) slots = 1024;
    size_t pow2 = 1;
    while (pow2 * 2 <= slots) pow2 *= 2;
    ttMask = pow2 - 1;
    try {
        TT.assign(pow2 * 2, TTEntry());
    } catch (...) {
        TT.clear();
        ttMask = 0;
        return;
    }
    ttFill = 0;
    ttGeneration = 0;
}

void clearTT() {
    std::fill(TT.begin(), TT.end(), TTEntry());
    ttFill = 0;
    ttGeneration = 0;
}

bool ttProbe(int depth, int& alpha, int& beta, Move& ttMove, int& outScore, int ply) {
    ttMove = Move();
    if (TT.empty()) return false;
    TTEntry* e = &TT[(pos.key & ttMask) * 2];
    TTEntry* hit = nullptr;
    for (int i = 0; i < 2; i++) {
        if (e[i].key == pos.key && e[i].depth > 0) { hit = &e[i]; break; }
    }
    if (!hit) return false;
    ttMove = hit->move;
    if (hit->depth < depth) return false;
    int score = hit->score;
    if (score > MATE_IN_MAX) score -= ply;
    else if (score < -MATE_IN_MAX) score += ply;
    outScore = score;
    if (ply == 0) return false;
    if (hit->bound == TT_EXACT) { alpha = beta = score; return true; }
    if (hit->bound == TT_LOWER && score >= beta) return true;
    if (hit->bound == TT_UPPER && score <= alpha) return true;
    return false;
}

void ttStore(int depth, int score, int bound, Move best, int ply) {
    if (TT.empty()) return;
    TTEntry* e = &TT[(pos.key & ttMask) * 2];
    int slot = -1;
    for (int i = 0; i < 2; i++) {
        if (e[i].key == pos.key) { slot = i; break; }
        if (e[i].depth == 0) { slot = i; break; }
        if (e[i].gen != ttGeneration) { slot = i; break; }
    }
    if (slot < 0)
        slot = (e[0].depth <= e[1].depth) ? 0 : 1;
    if (e[slot].key == pos.key && e[slot].depth > depth + 2 && bound != TT_EXACT)
        return;
    if (score > MATE_IN_MAX) score += ply;
    else if (score < -MATE_IN_MAX) score -= ply;
    if (e[slot].depth == 0) ++ttFill;
    e[slot].key = pos.key;
    e[slot].move = best;
    e[slot].score = (int16_t)score;
    e[slot].depth = (int8_t)std::min(depth, 127);
    e[slot].bound = (uint8_t)bound;
    e[slot].gen = (uint8_t)ttGeneration;
}

inline bool timeCheck() {
    if (stopped.load(std::memory_order_relaxed)) return true;
    if ((nodes & 1023ULL) == 0) {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - startTime).count();
        if (elapsed >= hardLimitMs) {
            stopped = true;
            return true;
        }
    }
    return false;
}

Move pvTable[MAX_PLY][MAX_PLY];
int pvLen[MAX_PLY];
u64 pathKeys[MAX_PLY];
Move killers[2][MAX_PLY];
Move countermoves[64][64];
int history[2][64][64];
int LMR[64][64];
Move rootBestMove;

void initLMR() {
    for (int d = 1; d < 64; d++) {
        for (int m = 1; m < 64; m++) {
            LMR[d][m] = (int)(0.75 + std::log((double)d) * std::log((double)m) / 2.25);
        }
    }
}

bool isRepetition(const Position& p, int ply) {
    int limit = std::min(p.rule50, 100);
    for (int i = (int)gameKeys.size() - 2; i >= 0 && i >= (int)gameKeys.size() - limit; i -= 2)
        if (gameKeys[i] == p.key) return true;
    for (int i = ply - 2; i >= 0 && i >= ply - limit; i -= 2)
        if (pathKeys[i] == p.key) return true;
    return false;
}

bool insufficientMaterial(const Position& p) {
    if (p.typeBB[PAWN] || p.typeBB[ROOK] || p.typeBB[QUEEN]) return false;
    int minors[2] = {0, 0};
    int bishops[2] = {0, 0};
    int bishopColors[2] = {0, 0};
    for (int c = 0; c < 2; c++) {
        minors[c] = popcount(p.pieces[pieceOf(c, KNIGHT)]) +
                    popcount(p.pieces[pieceOf(c, BISHOP)]);
        u64 b = p.pieces[pieceOf(c, BISHOP)];
        while (b) {
            int sq = popLsb(b);
            ++bishops[c];
            bishopColors[c] |= 1 << ((rankOf(sq) + fileOf(sq)) & 1);
        }
    }
    if (minors[0] == 0 && minors[1] == 0) return true;
    if (minors[0] <= 1 && minors[1] == 0) return true;
    if (minors[1] <= 1 && minors[0] == 0) return true;
    if (minors[0] == 1 && minors[1] == 1 && bishops[0] == 1 && bishops[1] == 1 &&
        bishopColors[0] == bishopColors[1] && bishopColors[0] != 0)
        return true;
    return false;
}

void pickMove(std::vector<Move>& moves, std::vector<int>& scores, size_t index) {
    size_t best = index;
    for (size_t i = index + 1; i < moves.size(); i++) {
        if (scores[i] > scores[best]) best = i;
    }
    if (best != index) {
        std::swap(moves[index], moves[best]);
        std::swap(scores[index], scores[best]);
    }
}

void scoreMoves(const Position& p, std::vector<Move>& moves, std::vector<int>& scores,
                Move ttMove, int ply, Move prev) {
    int us = p.sideToMove;
    scores.resize(moves.size());
    for (size_t i = 0; i < moves.size(); i++) {
        Move m = moves[i];
        int s = 0;
        if (m == ttMove) {
            s = 2000000;
        } else if (m.promo()) {
            s = 1500000 + SEE_VALUE[m.promo()];
        } else if (p.board[m.to()] || m.flag() == FLAG_EP) {
            int cap = (m.flag() == FLAG_EP) ? PAWN : typeOf(p.board[m.to()]);
            int att = typeOf(p.board[m.from()]);
            int sv = see(p, m);
            s = 1000000 + SEE_VALUE[cap] * 16 - SEE_VALUE[att];
            if (sv < 0) s = -1000000 - sv;
            else s += sv;
        } else if (killers[ply][0] == m) {
            s = 900000;
        } else if (killers[ply][1] == m) {
            s = 890000;
        } else if (prev != Move() && countermoves[prev.from()][prev.to()] == m) {
            s = 880000;
        } else {
            s = std::min(history[us][m.from()][m.to()], 500000);
        }
        scores[i] = s;
    }
}

int qsearch(Position& p, int alpha, int beta, int ply) {
    if (timeCheck()) return 0;
    ++nodes;
    if (ply >= MAX_PLY - 1) return evaluate(p);
    if (p.rule50 >= 100) return 0;

    bool inCheck = attacked(p, p.kingSq[p.sideToMove], p.sideToMove ^ 1);
    int stand = evaluate(p);
    if (!inCheck) {
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
    }

    std::vector<Move> moves;
    generateMoves(p, moves, !inCheck);
    std::vector<int> scores;
    scoreMoves(p, moves, scores, Move(), ply, Move());

    int legal = 0;
    for (size_t i = 0; i < moves.size(); i++) {
        pickMove(moves, scores, i);
        Move m = moves[i];
        bool isCapture = (p.board[m.to()] != 0 || m.flag() == FLAG_EP);
        if (!inCheck && isCapture && !m.promo()) {
            int cap = (m.flag() == FLAG_EP) ? PAWN : typeOf(p.board[m.to()]);
            if (stand + SEE_VALUE[cap] + 200 <= alpha) continue;
            if (see(p, m) < 0) continue;
        }
        Undo u;
        makeMove(p, m, u);
        if (attacked(p, p.kingSq[p.sideToMove ^ 1], p.sideToMove)) {
            unmakeMove(p, u);
            continue;
        }
        ++legal;
        int score = -qsearch(p, -beta, -alpha, ply + 1);
        unmakeMove(p, u);
        if (stopped) return 0;
        if (score >= beta) return score;
        if (score > alpha) alpha = score;
    }
    if (inCheck && legal == 0) return -MATE + ply;
    return alpha;
}

int search(Position& p, int depth, int alpha, int beta, int ply, bool canNull, Move prevMove) {
    if (timeCheck()) return 0;
    ++nodes;
    if (ply >= MAX_PLY - 1) return evaluate(p);
    pvLen[ply] = ply;
    pathKeys[ply] = p.key;

    if (ply > 0) {
        if (p.rule50 >= 100 || isRepetition(p, ply) || insufficientMaterial(p)) return 0;
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool inCheck = attacked(p, p.kingSq[p.sideToMove], p.sideToMove ^ 1);
    if (inCheck && ply < MAX_PLY - 2) ++depth;
    if (depth <= 0) return qsearch(p, alpha, beta, ply);

    int originalAlpha = alpha;
    Move ttMove;
    int ttScore;
    if (ttProbe(depth, alpha, beta, ttMove, ttScore, ply)) return ttScore;

    int eval = inCheck ? 0 : evaluate(p);
    bool isPV = (ply == 0) || ((beta - alpha) > 1);

    // Reverse futility pruning
    if (ply > 0 && !inCheck && !isPV && depth <= 6 && beta <= MATE_IN_MAX) {
        if (eval - 80 * depth >= beta) return eval;
    }

    // Null move pruning
    if (ply > 0 && !inCheck && canNull && depth >= 3 && eval >= beta && beta <= MATE_IN_MAX) {
        int nonPawn = 0;
        for (int t = KNIGHT; t <= QUEEN; t++)
            nonPawn += popcount(p.pieces[pieceOf(p.sideToMove, t)]);
        if (nonPawn > 0) {
            NullUndo nu;
            makeNull(p, nu);
            int R = 3 + depth / 6;
            int score = -search(p, depth - 1 - R, -beta, -beta + 1, ply + 1, false, Move());
            unmakeNull(p, nu);
            if (stopped) return 0;
            if (score >= beta) return score;
        }
    }

    std::vector<Move> moves;
    generateMoves(p, moves, false);
    std::vector<int> scores;
    scoreMoves(p, moves, scores, ttMove, ply, prevMove);

    int legal = 0;
    int bestScore = -MATE_INF;
    Move bestMove;
    int quietCount = 0;
    static const int FUTILITY[8] = {0, 100, 180, 260, 340, 420, 500, 580};

    for (size_t i = 0; i < moves.size(); i++) {
        pickMove(moves, scores, i);
        Move m = moves[i];
        bool isCapture = (p.board[m.to()] != 0 || m.flag() == FLAG_EP);
        bool isPromo = m.promo() != 0;

        if (!inCheck && legal > 0 && depth <= 6 && !isCapture && !isPromo) {
            if (eval + FUTILITY[std::min(depth, 7)] <= alpha) continue;
            if (quietCount >= 3 + depth * 2) continue;
        }

        Undo u;
        makeMove(p, m, u);
        if (attacked(p, p.kingSq[p.sideToMove ^ 1], p.sideToMove)) {
            unmakeMove(p, u);
            continue;
        }
        ++legal;

        bool givesCheck = attacked(p, p.kingSq[p.sideToMove], p.sideToMove ^ 1);
        int newDepth = depth - 1;
        int score;

        if (legal == 1) {
            score = -search(p, newDepth, -beta, -alpha, ply + 1, true, m);
        } else {
            int reduction = 0;
            if (depth >= 3 && legal > 3 && !inCheck && !givesCheck &&
                !isCapture && !isPromo && !isPV) {
                reduction = LMR[std::min(depth, 63)][std::min(legal, 63)];
                int hist = history[p.sideToMove][m.from()][m.to()];
                if (hist > 40000) --reduction;
                if (reduction >= newDepth) reduction = newDepth - 1;
                if (reduction < 0) reduction = 0;
            }
            score = -search(p, newDepth - reduction, -alpha - 1, -alpha, ply + 1, true, m);
            if (!stopped && score > alpha && reduction > 0)
                score = -search(p, newDepth, -alpha - 1, -alpha, ply + 1, true, m);
            if (!stopped && score > alpha && score < beta)
                score = -search(p, newDepth, -beta, -alpha, ply + 1, true, m);
        }
        unmakeMove(p, u);
        if (stopped) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
            if (score > alpha) {
                alpha = score;
                pvTable[ply][ply] = m;
                for (int j = ply + 1; j < pvLen[ply + 1]; j++)
                    pvTable[ply][j] = pvTable[ply + 1][j];
                pvLen[ply] = pvLen[ply + 1];
                if (score >= beta) {
                    if (!isCapture && !isPromo) {
                        if (killers[ply][1] != m) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = m;
                        }
                        int bonus = depth * depth;
                        int& h = history[p.sideToMove][m.from()][m.to()];
                        h += bonus - (int)((long long)h * bonus / 1024);
                        if (h > (1 << 20)) {
                            for (int c = 0; c < 2; c++)
                                for (int a = 0; a < 64; a++)
                                    for (int b = 0; b < 64; b++)
                                        history[c][a][b] /= 2;
                        }
                        if (prevMove != Move())
                            countermoves[prevMove.from()][prevMove.to()] = m;
                    }
                    break;
                }
            }
        }
        if (!isCapture && !isPromo) ++quietCount;
    }

    if (legal == 0) return inCheck ? (-MATE + ply) : 0;
    if (ply == 0) rootBestMove = bestMove;

    int bound = (bestScore >= beta) ? TT_LOWER :
                (bestScore > originalAlpha ? TT_EXACT : TT_UPPER);
    ttStore(depth, bestScore, bound, bestMove, ply);
    return bestScore;
}

u64 perft(Position& p, int depth) {
    if (depth == 0) return 1;
    std::vector<Move> moves;
    generateMoves(p, moves, false);
    u64 n = 0;
    for (Move m : moves) {
        Undo u;
        makeMove(p, m, u);
        if (attacked(p, p.kingSq[p.sideToMove ^ 1], p.sideToMove)) {
            unmakeMove(p, u);
            continue;
        }
        if (depth == 1) ++n;
        else n += perft(p, depth - 1);
        unmakeMove(p, u);
    }
    return n;
}

// ---------------------------------------------------------------------------
// Table initialization
// ---------------------------------------------------------------------------
void initTables() {
    for (int sq = 0; sq < 64; sq++) {
        int f = fileOf(sq);
        int r = rankOf(sq);

        if (r < 7) {
            if (f > 0) PawnAtt[WHITE][sq] |= bitOf(sq + 7);
            if (f < 7) PawnAtt[WHITE][sq] |= bitOf(sq + 9);
        }
        if (r > 0) {
            if (f > 0) PawnAtt[BLACK][sq] |= bitOf(sq - 9);
            if (f < 7) PawnAtt[BLACK][sq] |= bitOf(sq - 7);
        }
        if (r > 0) {
            if (f > 0) PawnAttackers[WHITE][sq] |= bitOf(sq - 9);
            if (f < 7) PawnAttackers[WHITE][sq] |= bitOf(sq - 7);
        }
        if (r < 7) {
            if (f > 0) PawnAttackers[BLACK][sq] |= bitOf(sq + 7);
            if (f < 7) PawnAttackers[BLACK][sq] |= bitOf(sq + 9);
        }

        static const int KNIGHT_D[8][2] = {
            {1, 2}, {2, 1}, {2, -1}, {1, -2},
            {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}
        };
        for (int d = 0; d < 8; d++) {
            int rr = r + KNIGHT_D[d][0];
            int ff = f + KNIGHT_D[d][1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                KnightAtt[sq] |= bitOf(rr * 8 + ff);
        }
        for (int dr = -1; dr <= 1; dr++) {
            for (int df = -1; df <= 1; df++) {
                if (!dr && !df) continue;
                int rr = r + dr;
                int ff = f + df;
                if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                    KingAtt[sq] |= bitOf(rr * 8 + ff);
            }
        }
    }

    for (int f = 0; f < 8; f++) {
        FileMask[f] = 0;
        for (int r = 0; r < 8; r++)
            FileMask[f] |= bitOf(r * 8 + f);
        AdjacentFiles[f] = 0;
        if (f > 0) AdjacentFiles[f] |= FileMask[f - 1];
        if (f < 7) AdjacentFiles[f] |= FileMask[f + 1];
    }

    for (int sq = 0; sq < 64; sq++) {
        int f = fileOf(sq);
        int r = rankOf(sq);
        PassedMask[WHITE][sq] = 0;
        PassedMask[BLACK][sq] = 0;
        for (int rr = r + 1; rr < 8; rr++) {
            for (int df = -1; df <= 1; df++) {
                int ff = f + df;
                if (ff >= 0 && ff < 8)
                    PassedMask[WHITE][sq] |= bitOf(rr * 8 + ff);
            }
        }
        for (int rr = r - 1; rr >= 0; rr--) {
            for (int df = -1; df <= 1; df++) {
                int ff = f + df;
                if (ff >= 0 && ff < 8)
                    PassedMask[BLACK][sq] |= bitOf(rr * 8 + ff);
            }
        }
    }

    initZobrist();
    initLMR();
    initMagics();
}

// ---------------------------------------------------------------------------
// Console / FEN output
// ---------------------------------------------------------------------------
std::string getFen(const Position& p) {
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int pc = p.board[r * 8 + f];
            if (!pc) {
                ++empty;
            } else {
                if (empty) { fen += char('0' + empty); empty = 0; }
                fen += " PNBRQK  pnbrqk"[pc];
            }
        }
        if (empty) fen += char('0' + empty);
        if (r) fen += '/';
    }
    fen += (p.sideToMove == WHITE) ? " w " : " b ";

    std::string castle;
    for (int c = 0; c < 2; c++) {
        if (use960) {
            if (p.rookFiles[c][1] >= 0)
                castle += char((c == WHITE ? 'A' : 'a') + p.rookFiles[c][1]);
            if (p.rookFiles[c][0] >= 0)
                castle += char((c == WHITE ? 'A' : 'a') + p.rookFiles[c][0]);
        } else {
            if (p.rookFiles[c][1] >= 0) castle += (c == WHITE ? 'K' : 'k');
            if (p.rookFiles[c][0] >= 0) castle += (c == WHITE ? 'Q' : 'q');
        }
    }
    if (castle.empty()) castle = "-";
    fen += castle;
    fen += ' ';
    fen += (p.ep >= 0) ? squareName(p.ep) : "-";
    fen += ' ';
    fen += std::to_string(p.rule50);
    fen += ' ';
    fen += std::to_string(p.fullmove);
    return fen;
}

void printBoard() {
    for (int r = 7; r >= 0; --r) {
        std::cout << r + 1 << " ";
        for (int f = 0; f < 8; ++f) {
            int pc = pos.board[r * 8 + f];
            std::cout << (pc ? " PNBRQK  pnbrqk"[pc] : '.') << ' ';
        }
        std::cout << '\n';
    }
    std::cout << "  a b c d e f g h\n";
    std::cout << "Side: " << (pos.sideToMove == WHITE ? "white" : "black")
              << "  EP: " << (pos.ep >= 0 ? squareName(pos.ep) : "-")
              << "  rule50: " << pos.rule50 << '\n';
    std::cout << "FEN: " << getFen(pos) << '\n';
    std::cout << "Key: 0x" << std::hex << std::uppercase << pos.key << std::dec << std::nouppercase << '\n';
}

// ---------------------------------------------------------------------------
// Search driver / time management
// ---------------------------------------------------------------------------
int moveOverhead = 50;
std::thread searchThread;

struct SearchLimits {
    int maxDepth = 64;
    u64 maxNodes = 0;
    int moveTime = 0;
    int wtime = 0;
    int btime = 0;
    int winc = 0;
    int binc = 0;
    bool infinite = false;
};

void printInfo(int depth, int score, Move pv[][MAX_PLY], int len) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - startTime).count();
    u64 nps = (elapsed > 0) ? (u64)(nodes * 1000 / (u64)elapsed) : nodes;
    size_t total = (ttMask + 1) * 2;
    int hashfull = total ? (int)(ttFill * 100 / total) : 0;

    std::cout << "info depth " << depth << " score ";
    if (std::abs(score) > MATE_IN_MAX) {
        int mate = (MATE - std::abs(score) + 1) / 2;
        if (score < 0) mate = -mate;
        std::cout << "mate " << mate;
    } else {
        std::cout << "cp " << score;
    }
    std::cout << " nodes " << nodes << " nps " << nps
              << " hashfull " << hashfull << " time " << elapsed << " pv";
    int n = std::max(1, len);
    for (int i = 0; i < n; i++) {
        Move m = pv[0][i];
        if (m == Move()) break;
        std::cout << ' ' << moveToUci(m, use960);
    }
    std::cout << std::endl;
}

void searchRoot(SearchLimits lim) {
    ttGeneration = (ttGeneration + 1) & 255;
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < MAX_PLY; i++)
            killers[c][i] = Move();

    rootBestMove = Move();
    int prevScore = 0;
    int stable = 0;
    Move lastMove;

    for (int depth = 1; depth <= lim.maxDepth; depth++) {
        int alpha = -MATE_INF;
        int beta = MATE_INF;
        int delta = 25;
        if (depth >= 4) {
            alpha = std::max(-MATE_INF, prevScore - delta);
            beta = std::min(MATE_INF, prevScore + delta);
        }

        int score = 0;
        while (true) {
            score = search(pos, depth, alpha, beta, 0, true, Move());
            if (stopped) break;
            if (score <= alpha) {
                alpha = std::max(-MATE_INF, alpha - delta);
                delta *= 2;
            } else if (score >= beta) {
                beta = std::min(MATE_INF, beta + delta);
                delta *= 2;
            } else {
                break;
            }
            if (delta > MATE_INF) {
                alpha = -MATE_INF;
                beta = MATE_INF;
            }
        }
        if (stopped) break;

        Move best = (rootBestMove != Move()) ? rootBestMove : pvTable[0][0];
        if (best == Move()) break;
        pvTable[0][0] = best;

        printInfo(depth, score, pvTable, pvLen[0]);

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - startTime).count();

        if (best == lastMove && std::abs(score - prevScore) < 12)
            ++stable;
        else
            stable = 0;
        lastMove = best;
        prevScore = score;

        if (std::abs(score) > MATE_IN_MAX) break;
        if (lim.maxNodes && nodes >= lim.maxNodes) break;

        if (!lim.infinite && lim.moveTime == 0) {
            if (stable >= 5 && elapsed > softLimitMs / 2) break;
            if (elapsed >= softLimitMs) break;
        }
    }

    Move best = rootBestMove;
    if (best == Move()) {
        std::vector<Move> moves;
        generateMoves(pos, moves, false);
        for (Move m : moves) {
            Undo u;
            makeMove(pos, m, u);
            bool legal = !attacked(pos, pos.kingSq[pos.sideToMove ^ 1], pos.sideToMove);
            unmakeMove(pos, u);
            if (legal) { best = m; break; }
        }
    }

    std::cout << "bestmove " << ((best != Move()) ? moveToUci(best, use960) : "0000")
              << std::endl;
}

void stopSearch() {
    stopped = true;
    if (searchThread.joinable())
        searchThread.join();
}

void startSearch(SearchLimits lim) {
    ++searchId;
    stopped = false;
    nodes = 0;
    startTime = std::chrono::steady_clock::now();

    int myTime = (pos.sideToMove == WHITE) ? lim.wtime : lim.btime;
    int myInc = (pos.sideToMove == WHITE) ? lim.winc : lim.binc;
    int soft = 1000;
    int hard = 1000;

    if (lim.moveTime > 0) {
        soft = hard = lim.moveTime;
    } else if (lim.infinite) {
        soft = hard = 100000000;
    } else if (myTime > 0) {
        int alloc = myTime / 55 + (int)(myInc * 0.75);
        if (alloc < 10) alloc = 10;
        int reserve = std::min(moveOverhead, myTime / 4);
        soft = std::max(1, myTime - reserve);
        soft = std::min(soft, alloc);
        hard = std::min(myTime, (int)(soft * 1.8) + 20);
        if (hard <= soft) hard = soft + 10;
    }

    softLimitMs = soft;
    hardLimitMs = hard;

    // Hard limit is enforced by timeCheck() every 1024 nodes. This avoids
    // a timer-thread race with a subsequent "go" command.
    searchThread = std::thread(searchRoot, lim);
}

// ---------------------------------------------------------------------------
// UCI handlers
// ---------------------------------------------------------------------------
void handlePosition(std::istringstream& iss) {
    stopSearch();

    std::string tok;
    iss >> tok;
    if (tok == "startpos") {
        setFen(pos, START_FEN);
        iss >> tok;
    } else if (tok == "fen") {
        std::string part, fen;
        while (iss >> part) {
            if (part == "moves") {
                tok = "moves";
                break;
            }
            if (!fen.empty()) fen += ' ';
            fen += part;
        }
        if (!fen.empty()) setFen(pos, fen);
    }

    gameKeys.clear();
    gameKeys.push_back(pos.key);

    if (tok == "moves") {
        std::string mv;
        while (iss >> mv) {
            Move m = parseMove(pos, mv);
            if (m == Move()) break;
            Undo u;
            makeMove(pos, m, u);
            gameKeys.push_back(pos.key);
        }
    }
}

void handleGo(std::istringstream& iss) {
    stopSearch();

    SearchLimits lim;
    bool haveLimit = false;
    std::string tok;

    while (iss >> tok) {
        if (tok == "depth") {
            int d = 64;
            iss >> d;
            lim.maxDepth = std::max(1, std::min(64, d));
            haveLimit = true;
        } else if (tok == "nodes") {
            unsigned long long n = 0;
            iss >> n;
            lim.maxNodes = (u64)n;
            haveLimit = true;
        } else if (tok == "movetime") {
            int ms = 0;
            iss >> ms;
            lim.moveTime = std::max(0, ms);
            haveLimit = true;
        } else if (tok == "wtime") {
            iss >> lim.wtime;
            haveLimit = true;
        } else if (tok == "btime") {
            iss >> lim.btime;
            haveLimit = true;
        } else if (tok == "winc") {
            iss >> lim.winc;
            haveLimit = true;
        } else if (tok == "binc") {
            iss >> lim.binc;
            haveLimit = true;
        } else if (tok == "infinite") {
            lim.infinite = true;
            haveLimit = true;
        } else if (tok == "ponder") {
            haveLimit = true;
        } else if (tok == "perft") {
            int depth = 3;
            iss >> depth;
            if (depth < 1) depth = 1;
            if (depth > 7) depth = 7;
            auto start = std::chrono::steady_clock::now();
            u64 n = perft(pos, depth);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count();
            std::cout << "Nodes searched: " << n << "\n";
            std::cout << "Time: " << ms << " ms  NPS: "
                      << (ms > 0 ? n * 1000 / (u64)ms : n) << std::endl;
            return;
        }
    }

    if (!haveLimit) lim.infinite = true;
    startSearch(lim);
}

void handleSetOption(std::istringstream& iss) {
    stopSearch();

    std::string line, token;
    std::getline(iss, line);
    std::istringstream ls(line);
    std::vector<std::string> tokens;
    while (ls >> token) tokens.push_back(token);

    size_t namePos = std::string::npos;
    size_t valPos = std::string::npos;
    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] == "name") namePos = i;
        if (tokens[i] == "value") valPos = i;
    }
    if (namePos == std::string::npos) return;

    std::string name, value;
    for (size_t i = namePos + 1; i < tokens.size(); i++) {
        if (valPos != std::string::npos && i >= valPos) break;
        if (!name.empty()) name += ' ';
        name += tokens[i];
    }
    if (valPos != std::string::npos) {
        for (size_t i = valPos + 1; i < tokens.size(); i++) {
            if (!value.empty()) value += ' ';
            value += tokens[i];
        }
    }

    if (name == "Hash") {
        resizeTT(std::atoi(value.c_str()));
    } else if (name == "Move Overhead") {
        moveOverhead = std::max(0, std::min(5000, std::atoi(value.c_str())));
    } else if (name == "UCI_Chess960") {
        use960 = (value == "true" || value == "1");
    } else if (name == "Clear Hash") {
        clearTT();
    }
}

void resetForNewGame() {
    stopSearch();
    clearTT();
    gameKeys.clear();
    setFen(pos, START_FEN);
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++)
                history[c][i][j] = 0;
    for (int i = 0; i < 64; i++)
        for (int j = 0; j < 64; j++)
            countermoves[i][j] = Move();
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < MAX_PLY; i++)
            killers[c][i] = Move();
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    initTables();
    setFen(pos, START_FEN);
    resizeTT(16);
    moveOverhead = 50;

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        if (cmd == "uci") {
            std::cout << "id name Aegis 2.0\n";
            std::cout << "id author Aegis Project\n";
            std::cout << "option name Hash type spin default 16 min 1 max 2048\n";
            std::cout << "option name Move Overhead type spin default 50 min 0 max 5000\n";
            std::cout << "option name UCI_Chess960 type check default false\n";
            std::cout << "option name Clear Hash type button\n";
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            resetForNewGame();
        } else if (cmd == "position") {
            handlePosition(iss);
        } else if (cmd == "go") {
            handleGo(iss);
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "ponderhit") {
            // The timer/search continues; bestmove is printed on stop.
        } else if (cmd == "quit") {
            stopSearch();
            break;
        } else if (cmd == "setoption") {
            handleSetOption(iss);
        } else if (cmd == "d") {
            stopSearch();
            printBoard();
        } else if (cmd == "eval") {
            stopSearch();
            std::cout << "Static evaluation: " << evaluate(pos)
                      << " cp (side to move)" << std::endl;
        } else if (cmd == "perft") {
            stopSearch();
            int depth = 3;
            iss >> depth;
            if (depth < 1) depth = 1;
            if (depth > 7) depth = 7;
            auto start = std::chrono::steady_clock::now();
            u64 n = perft(pos, depth);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count();
            std::cout << "Nodes searched: " << n << "\n";
            std::cout << "Time: " << ms << " ms  NPS: "
                      << (ms > 0 ? n * 1000 / (u64)ms : n) << std::endl;
        }
    }

    stopSearch();
    return 0;
}



