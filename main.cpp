// Aegis 2.0 - UCI Chess Engine by Aegis Team
// Tournament-strength engine with Chess960 support
// Compile: g++ -O3 -march=native -flto -std=c++17 main.cpp -o aegis2

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace std;

// ============================================================
//  TYPE DEFINITIONS
// ============================================================

using U64 = uint64_t;
using U16 = uint16_t;
using U8  = uint8_t;
using I32 = int32_t;
using I16 = int16_t;

// ============================================================
//  ENUMERATIONS
// ============================================================

enum Color : int { WHITE, BLACK, NO_COLOR, COLOR_NB = 2 };
enum PieceType : int {
    NO_PIECE_TYPE = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3,
    ROOK = 4, QUEEN = 5, KING = 6, PIECE_TYPE_NB = 7
};
enum Direction : int {
    NORTH = 8, EAST = 1, SOUTH = -8, WEST = -1,
    NORTH_EAST = 9, NORTH_WEST = 7, SOUTH_EAST = -7, SOUTH_WEST = -9
};
enum CastlingRights {
    // Chess960-style: per-file rights. Bits 0-3 for white a-h, bits 4-7 for black a-h.
    // But we use rook file positions stored in board state. For simplicity, use standard flags.
    NO_CASTLE = 0,
    WK = 1, WQ = 2, BK = 4, BQ = 8,
    ALL_CASTLES = 15
};
enum MoveType : int {
    NORMAL = 0, PROMOTION = 1, EN_PASSANT = 2, CASTLING = 3
};

// ============================================================
//  SQUARES
// ============================================================

enum Square : int {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    NO_SQUARE = 64
};

inline Square& operator++(Square& s) { s = Square(int(s) + 1); return s; }
inline Color operator~(Color c) { return Color(c ^ 1); }
inline Square operator+(Square s, Direction d) { return Square(int(s) + int(d)); }
inline Square operator-(Square s, Direction d) { return Square(int(s) - int(d)); }

inline int file_of(Square s) { return int(s) & 7; }
inline int rank_of(Square s) { return int(s) >> 3; }
inline Square make_square(int f, int r) { return Square((r << 3) | f); }
inline int square_distance(Square a, Square b) {
    return max(abs(file_of(a) - file_of(b)), abs(rank_of(a) - rank_of(b)));
}

const char* const SQ_TO_COORD[] = {
    "a1","b1","c1","d1","e1","f1","g1","h1",
    "a2","b2","c2","d2","e2","f2","g2","h2",
    "a3","b3","c3","d3","e3","f3","g3","h3",
    "a4","b4","c4","d4","e4","f4","g4","h4",
    "a5","b5","c5","d5","e5","f5","g5","h5",
    "a6","b6","c6","d6","e6","f6","g6","h6",
    "a7","b7","c7","d7","e7","f7","g7","h7",
    "a8","b8","c8","d8","e8","f8","g8","h8"
};

inline Square coord_to_square(const string& s) {
    return make_square(s[0] - 'a', s[1] - '1');
}

// ============================================================
//  BITBOARD OPERATIONS
// ============================================================

inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline Square lsb(U64 b) { return Square(__builtin_ctzll(b)); }
inline Square pop_lsb(U64& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}
inline bool bit_is_set(U64 b, int s) { return b & (1ULL << s); }

inline U64 FILE_A_BB = 0x0101010101010101ULL;
inline U64 FILE_B_BB = 0x0202020202020202ULL;
inline U64 FILE_C_BB = 0x0404040404040404ULL;
inline U64 FILE_D_BB = 0x0808080808080808ULL;
inline U64 FILE_E_BB = 0x1010101010101010ULL;
inline U64 FILE_F_BB = 0x2020202020202020ULL;
inline U64 FILE_G_BB = 0x4040404040404040ULL;
inline U64 FILE_H_BB = 0x8080808080808080ULL;
U64 FILE_BB[8];
U64 RANK_BB[8];
U64 SQUARE_BB[64];
U64 adjacent_files_bb[8];
U64 forward_ranks_bb[COLOR_NB][8];
U64 passed_pawn_mask[COLOR_NB][64];
U64 king_zone[64];
U64 pawn_attacks[COLOR_NB][64];
U64 knight_attacks[64];
U64 king_attacks[64];
U64 between_bb[64][64];
U64 line_bb[64][64];

inline U64 shift_bb(Direction d, U64 b) {
    if (d == NORTH)       return b << 8;
    if (d == SOUTH)       return b >> 8;
    if (d == EAST)        return (b & ~FILE_H_BB) << 1;
    if (d == WEST)        return (b & ~FILE_A_BB) >> 1;
    if (d == NORTH_EAST)  return (b & ~FILE_H_BB) << 9;
    if (d == NORTH_WEST)  return (b & ~FILE_A_BB) << 7;
    if (d == SOUTH_EAST)  return (b & ~FILE_H_BB) >> 7;
    if (d == SOUTH_WEST)  return (b & ~FILE_A_BB) >> 9;
    return 0;
}

void init_bitboards() {
    for (int f = 0; f < 8; ++f) FILE_BB[f] = FILE_A_BB << f;
    for (int r = 0; r < 8; ++r) RANK_BB[r] = 0xFFULL << (r * 8);
    for (int s = 0; s < 64; ++s) SQUARE_BB[s] = 1ULL << s;

    for (int f = 0; f < 8; ++f) {
        adjacent_files_bb[f] = 0;
        if (f > 0) adjacent_files_bb[f] |= FILE_BB[f-1];
        if (f < 7) adjacent_files_bb[f] |= FILE_BB[f+1];
    }

    for (int c = 0; c < 2; ++c) {
        for (int r = 0; r < 8; ++r) {
            forward_ranks_bb[c][r] = 0;
            if (c == WHITE) {
                for (int rr = r + 1; rr < 8; ++rr) forward_ranks_bb[c][r] |= RANK_BB[rr];
            } else {
                for (int rr = 0; rr < r; ++rr) forward_ranks_bb[c][r] |= RANK_BB[rr];
            }
        }
    }

    // Attacks
    for (int s = 0; s < 64; ++s) {
        int f = file_of(Square(s)), r = rank_of(Square(s));
        knight_attacks[s] = 0;
        int kd[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
        for (auto& d : kd) {
            int nf = f + d[0], nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                knight_attacks[s] |= SQUARE_BB[make_square(nf, nr)];
        }
        king_attacks[s] = 0;
        for (int dr = -1; dr <= 1; ++dr)
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                    king_attacks[s] |= SQUARE_BB[make_square(nf, nr)];
            }
        pawn_attacks[WHITE][s] = shift_bb(NORTH, SQUARE_BB[s] & ~FILE_A_BB) >> 0 | shift_bb(NORTH, SQUARE_BB[s] & ~FILE_H_BB);
        pawn_attacks[WHITE][s] = shift_bb(NORTH_EAST, SQUARE_BB[s]) | shift_bb(NORTH_WEST, SQUARE_BB[s]);
        pawn_attacks[BLACK][s] = shift_bb(SOUTH_EAST, SQUARE_BB[s]) | shift_bb(SOUTH_WEST, SQUARE_BB[s]);

        passed_pawn_mask[WHITE][s] = forward_ranks_bb[WHITE][r] & (FILE_BB[f] | adjacent_files_bb[f]);
        passed_pawn_mask[BLACK][s] = forward_ranks_bb[BLACK][r] & (FILE_BB[f] | adjacent_files_bb[f]);

        // King zone: the 3x4 area in front of king plus king square
        U64 zone = king_attacks[s] | SQUARE_BB[s];
        if (c == 0) zone |= shift_bb(NORTH, zone); // doesn't matter for king zone
        // Simpler: king attacks of the square and the square in front
        king_zone[s] = king_attacks[s] | SQUARE_BB[s];
        // Add squares one step ahead of king attacks
        king_zone[s] |= shift_bb(NORTH, king_attacks[s]) | shift_bb(SOUTH, king_attacks[s]);
        // Just use the standard: square itself + all king neighbors
        king_zone[s] = king_attacks[s] | SQUARE_BB[s];
    }

    // Between and line bitboards
    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            between_bb[s1][s2] = 0;
            line_bb[s1][s2] = 0;
            if (s1 == s2) continue;
            int f1 = file_of(Square(s1)), r1 = rank_of(Square(s1));
            int f2 = file_of(Square(s2)), r2 = rank_of(Square(s2));
            int df = f2 - f1, dr = r2 - r1;
            if (df != 0 && dr != 0 && abs(df) != abs(dr)) continue;
            int dir_f = (df == 0) ? 0 : (df > 0 ? 1 : -1);
            int dir_r = (dr == 0) ? 0 : (dr > 0 ? 1 : -1);
            U64 line = 0;
            U64 between = 0;
            int nf = f1, nr = r1;
            while (true) {
                nf += dir_f; nr += dir_r;
                if (nf < 0 || nf > 7 || nr < 0 || nr > 7) break;
                Square s = make_square(nf, nr);
                line |= SQUARE_BB[s];
                if (s == Square(s2)) break;
                between |= SQUARE_BB[s];
            }
            // Add s1 and s2 to line
            line |= SQUARE_BB[s1] | SQUARE_BB[s2];
            between_bb[s1][s2] = between;
            line_bb[s1][s2] = line;
        }
    }
}

// ============================================================
//  MAGIC BITBOARDS
// ============================================================

struct Magic {
    U64* attacks;
    U64 mask;
    U64 magic;
    int shift;
};

Magic bishop_magics[64];
Magic rook_magics[64];
U64 bishop_attacks[64][512];
U64 rook_attacks[64][4096];

// Magic numbers (commonly used, proven correct)
const U64 BISHOP_MAGICS[64] = {
    0x40040844404084ULL, 0x2004208a004208ULL, 0x10190041080202ULL, 0x108060845042010ULL,
    0x581104180800210ULL, 0x2112080446200010ULL, 0x1080820820060210ULL, 0x3c0808410220200ULL,
    0x400484408202100ULL, 0x1001008208204100ULL, 0x404080800400208ULL, 0x124080820080811ULL,
    0x208004800801080ULL, 0x200200042041000ULL, 0x142080080100808ULL, 0x44080048840080ULL,
    0x40840108080c00ULL, 0x100840800888208ULL, 0x10088040800802ULL, 0x28408010080208ULL,
    0x20608080040a0ULL, 0x40080840088ULL, 0x10040480040ULL, 0x10008804202040ULL,
    0x8008440102ULL, 0x41002848048ULL, 0x10808081800420ULL, 0x820810004200ULL,
    0x8080102008ULL, 0x2008080040080ULL, 0x14040008804010ULL, 0x214040010084ULL,
    0x1024042020004ULL, 0x20800800880ULL, 0x10800400e008ULL, 0x4440800808ULL,
    0x180020044440080ULL, 0x400100808080400ULL, 0x8088401040ULL, 0x808044040100ULL,
    0x2000488802084000ULL, 0x202008408400ULL, 0x4000888020080400ULL, 0x8000404808080ULL,
    0x800020110080200ULL, 0x482010008480100ULL, 0x800840820400200ULL, 0x2001004040008000ULL,
    0x100080040400ULL, 0x880200480808ULL, 0x4008040804010ULL, 0x10100840404200ULL,
    0x80008020801000ULL, 0x4412080404ULL, 0x201008040040ULL, 0x100008208400802ULL,
    0x80204800240ULL, 0x1202004002880ULL, 0x108060040200ULL, 0x80440202004808ULL,
    0x4004208810008ULL, 0x4040201808008ULL, 0x200208408ULL, 0x100428808080040ULL
};

const U64 ROOK_MAGICS[64] = {
    0x8a80104000800020ULL, 0x140002000100040ULL, 0x2801880a0017001ULL, 0x100081001000420ULL,
    0x200020010080420ULL, 0x3001c0002010008ULL, 0x8480008002000100ULL, 0x2080088004402900ULL,
    0x800098204000ULL, 0x2024401000200040ULL, 0x100802000801000ULL, 0x120800800801000ULL,
    0x208808088000400ULL, 0x280220080040080ULL, 0x2200800100020080ULL, 0x801000060821100ULL,
    0x80044006422000ULL, 0x100808020004000ULL, 0x12108a0010204200ULL, 0x140848010000802ULL,
    0x4818000801004200ULL, 0x400002040080800ULL, 0x2000840504006000ULL, 0x8008840010010200ULL,
    0x2080040080800200ULL, 0x1000224088080400ULL, 0x40000802008080ULL, 0x401080080800800ULL,
    0x8208004004010200ULL, 0x480400080088020ULL, 0x808002000204080ULL, 0x240008001020808ULL,
    0x402020200200080ULL, 0x20010080042008ULL, 0x80008001004200ULL, 0x800800801400ULL,
    0x140400080080800ULL, 0x40000200808004ULL, 0x1000400800801ULL, 0x400000204400800ULL,
    0x200440080080800ULL, 0x404000804080020ULL, 0x800800100400ULL, 0x800040080210080ULL,
    0x208800080080100ULL, 0x20004808008020ULL, 0x1000020880400ULL, 0x400400040800200ULL,
    0x100400880800400ULL, 0x40000280240080ULL, 0x8008800040800200ULL, 0x40000808800200ULL,
    0x2000480800800ULL, 0x200808400808000ULL, 0x80100020004008ULL, 0x40000020080040ULL,
    0x400800880080040ULL, 0x200084000800ULL, 0x8100082040208ULL, 0x400000104080004ULL,
    0x280009020041000ULL, 0x80400028110409ULL, 0x28000200400808ULL, 0x100080080284ULL
};

U64 sliding_attacks(PieceType pt, Square sq, U64 occupied) {
    assert(pt == BISHOP || pt == ROOK);
    U64 attacks = 0;
    int dr[4], df[4];
    if (pt == BISHOP) {
        int d[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
        for (int i = 0; i < 4; ++i) { dr[i] = d[i][0]; df[i] = d[i][1]; }
    } else {
        int d[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
        for (int i = 0; i < 4; ++i) { dr[i] = d[i][0]; df[i] = d[i][1]; }
    }
    int f = file_of(sq), r = rank_of(sq);
    for (int i = 0; i < 4; ++i) {
        for (int n = 1; n < 8; ++n) {
            int nf = f + df[i] * n;
            int nr = r + dr[i] * n;
            if (nf < 0 || nf > 7 || nr < 0 || nr > 7) break;
            Square s = make_square(nf, nr);
            attacks |= SQUARE_BB[s];
            if (occupied & SQUARE_BB[s]) break;
        }
    }
    return attacks;
}

U64 bishop_mask(Square sq) {
    U64 attacks = sliding_attacks(BISHOP, sq, 0);
    // Remove edges
    attacks &= ~RANK_BB[0] & ~RANK_BB[7] & ~FILE_A_BB & ~FILE_H_BB;
    // But also remove the current square? Already not there.
    // Actually we mask out the outer rim so we don't need them in the blocker mask.
    return attacks;
}

U64 rook_mask(Square sq) {
    U64 attacks = sliding_attacks(ROOK, sq, 0);
    int f = file_of(sq), r = rank_of(sq);
    // Remove edges except same file/rank
    U64 mask = 0;
    for (int rr = r + 1; rr < 7; ++rr) mask |= SQUARE_BB[make_square(f, rr)];
    for (int rr = r - 1; rr > 0; --rr) mask |= SQUARE_BB[make_square(f, rr)];
    for (int ff = f + 1; ff < 7; ++ff) mask |= SQUARE_BB[make_square(ff, r)];
    for (int ff = f - 1; ff > 0; --ff) mask |= SQUARE_BB[make_square(ff, r)];
    return mask;
}

U64 get_blockers(int index, U64 mask) {
    U64 blockers = 0;
    int bits = popcount(mask);
    for (int i = 0; i < bits; ++i) {
        Square sq = pop_lsb(mask);
        if (index & (1 << i))
            blockers |= SQUARE_BB[sq];
    }
    return blockers;
}

void init_magics(PieceType pt, Magic magics[], U64 attacks[][512], const U64 magic_vals[]) {
    for (int sq = 0; sq < 64; ++sq) {
        Magic& m = magics[sq];
        m.mask = (pt == BISHOP) ? bishop_mask(Square(sq)) : rook_mask(Square(sq));
        m.magic = magic_vals[sq];
        m.shift = 64 - popcount(m.mask);
        m.attacks = (pt == BISHOP) ? bishop_attacks[sq] : (U64*)rook_attacks[sq];

        int n = popcount(m.mask);
        for (int i = 0; i < (1 << n); ++i) {
            U64 blockers = get_blockers(i, m.mask);
            U64 atk = sliding_attacks(pt, Square(sq), blockers);
            U64 idx = (blockers * m.magic) >> m.shift;
            if (pt == ROOK)
                rook_attacks[sq][idx] = atk;
            else
                bishop_attacks[sq][idx] = atk;
        }
    }
}

inline U64 bishop_attack(Square sq, U64 occ) {
    Magic& m = bishop_magics[sq];
    return bishop_attacks[sq][((occ & m.mask) * m.magic) >> m.shift];
}
inline U64 rook_attack(Square sq, U64 occ) {
    Magic& m = rook_magics[sq];
    return rook_attacks[sq][((occ & m.mask) * m.magic) >> m.shift];
}
inline U64 queen_attack(Square sq, U64 occ) {
    return bishop_attack(sq, occ) | rook_attack(sq, occ);
}
inline U64 attacks_by(PieceType pt, Square sq, U64 occ) {
    switch (pt) {
        case KNIGHT: return knight_attacks[sq];
        case BISHOP: return bishop_attack(sq, occ);
        case ROOK:   return rook_attack(sq, occ);
        case QUEEN:  return queen_attack(sq, occ);
        case KING:   return king_attacks[sq];
        default: return 0;
    }
}

// ============================================================
//  MOVE ENCODING
// ============================================================

struct Move {
    U16 data = 0;

    Move() = default;
    Move(Square from, Square to, MoveType mt, PieceType promo = KNIGHT) {
        data = (U16(from) << 10) | (U16(to) << 4) | (U16(mt) << 2) | U16(promo - KNIGHT);
    }
    Move(U16 d) : data(d) {}

    Square from_sq() const { return Square((data >> 10) & 0x3F); }
    Square to_sq()   const { return Square((data >> 4) & 0x3F); }
    MoveType type()  const { return MoveType((data >> 2) & 3); }
    PieceType promotion() const { return PieceType((data & 3) + KNIGHT); }

    bool is_ok()     const { return data != 0; }
    bool is_castle() const { return type() == CASTLING; }
    bool is_ep()     const { return type() == EN_PASSANT; }
    bool is_promo()  const { return type() == PROMOTION; }

    bool operator==(const Move& m) const { return data == m.data; }
    bool operator!=(const Move& m) const { return data != m.data; }
};

const Move NO_MOVE = Move();

string move_to_uci(Move m, bool chess960);
Move move_from_uci(const string& uci, bool chess960);

// ============================================================
//  BOARD STATE
// ============================================================

struct StateInfo {
    U64 zobrist = 0;
    U64 pawn_hash = 0;
    U64 material_hash = 0;
    Square ep_sq = NO_SQUARE;
    U8 castling = 0;
    U8 halfmove = 0;
    int captured_piece = NO_PIECE_TYPE;
    PieceType captured_pt = NO_PIECE_TYPE;
    // For castling: need to restore rook positions
    Square rook_from = NO_SQUARE;
    Square rook_to = NO_SQUARE;
    bool in_check = false;
    I32 static_eval = 0;
    int plies_from_null = 0;
    Move move = NO_MOVE;
};

struct Board {
    // Piece bitboards: pieces[color][pieceType]
    U64 pieces[COLOR_NB][PIECE_TYPE_NB] = {};
    U64 by_color[COLOR_NB] = {};
    U64 all_pieces = 0;
    U8 board[64] = {}; // piece code: bit 3 for color, bits 0-2 for type
    Color side_to_move = WHITE;
    StateInfo state;
    int game_ply = 0;
    bool chess960 = false;

    // For castling: rook square locations (Chess960 native)
    // castling rights stored as bitmask; but we need rook squares.
    // We'll compute them: king is on e1/e8 in standard, but in 960 can be anywhere.
    // We keep: castling rights as bits WK=1,WQ=2,BK=4,BQ=8 standard meaning king-side / queen-side
    // but for 960 we need to track which rook files. Simplification: track rook files separately.
    U8 castle_rook_sq[4]; // 0: WK, 1: WQ, 2: BK, 3: BQ  - rook square or NO_SQUARE

    void clear();
    void set_fen(const string& fen);
    string fen(bool chess960 = false) const;
    bool is_check() const;
    bool is_attacked(Color by, Square s, U64 occ) const;
    U64 attacks_to(Square s, U64 occ, Color by) const;
    void put_piece(PieceType pt, Color c, Square s);
    void remove_piece(Square s);
    PieceType piece_on(Square s) const;
    Color color_on(Square s) const;

    void do_move(Move m, StateInfo& new_state);
    void undo_move(Move m, const StateInfo& old_state);
    void do_null_move(StateInfo& new_state);
    void undo_null_move(const StateInfo& old_state);

    bool is_capture(Move m) const;
    bool is_tactical(Move m) const;

    // Castling helpers
    bool can_castle(Color c, bool kingside) const {
        return state.castling & (kingside ? (c == WHITE ? WK : BK) : (c == WHITE ? WQ : BQ));
    }
    Square king_square(Color c) const {
        U64 b = pieces[c][KING];
        return b ? lsb(b) : NO_SQUARE;
    }
    bool has_non_pawn_material(Color c) const {
        return (by_color[c] ^ pieces[c][PAWN] ^ pieces[c][KING]) != 0;
    }
    bool opposite_bishops() const {
        return popcount(pieces[WHITE][BISHOP]) == 1 &&
               popcount(pieces[BLACK][BISHOP]) == 1 &&
               ((bishop_attack_square_color(WHITE) != bishop_attack_square_color(BLACK)));
    }
    int bishop_attack_square_color(Color c) const {
        U64 b = pieces[c][BISHOP];
        if (!b) return -1;
        Square s = lsb(b);
        return (file_of(s) + rank_of(s)) & 1;
    }

    int piece_count(Color c, PieceType pt) const { return popcount(pieces[c][pt]); }

    // For SEE
    U64 attackers_to(Square s, U64 occ) const {
        return attacks_to(s, occ, WHITE) | attacks_to(s, occ, BLACK);
    }
    I32 see(Move m) const;
};

// ============================================================
//  ZOBRIST HASH
// ============================================================

struct Zobrist {
    U64 psq[PIECE_TYPE_NB][COLOR_NB][64];
    U64 castling[16];
    U64 ep_square[64];
    U64 side_to_move;
} Zob;

U64 prng(U64& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 2685821657736338717ULL;
}

void init_zobrist() {
    U64 seed = 1070372;
    for (int pt = NO_PIECE_TYPE; pt < PIECE_TYPE_NB; ++pt)
        for (int c = 0; c < COLOR_NB; ++c)
            for (int s = 0; s < 64; ++s)
                Zob.psq[pt][c][s] = prng(seed);
    for (int i = 0; i < 16; ++i)
        Zob.castling[i] = prng(seed);
    for (int s = 0; s < 64; ++s)
        Zob.ep_square[s] = prng(seed);
    Zob.side_to_move = prng(seed);
}

// ============================================================
//  BOARD IMPLEMENTATION
// ============================================================

void Board::clear() {
    memset(pieces, 0, sizeof(pieces));
    memset(by_color, 0, sizeof(by_color));
    all_pieces = 0;
    for (int s = 0; s < 64; ++s) board[s] = 0;
    side_to_move = WHITE;
    state = StateInfo();
    game_ply = 0;
    for (int i = 0; i < 4; ++i) castle_rook_sq[i] = NO_SQUARE;
}

void Board::put_piece(PieceType pt, Color c, Square s) {
    pieces[c][pt] |= SQUARE_BB[s];
    by_color[c] |= SQUARE_BB[s];
    all_pieces |= SQUARE_BB[s];
    board[s] = (c << 3) | pt;
}

void Board::remove_piece(Square s) {
    PieceType pt = piece_on(s);
    Color c = color_on(s);
    if (pt == NO_PIECE_TYPE) return;
    pieces[c][pt] &= ~SQUARE_BB[s];
    by_color[c] &= ~SQUARE_BB[s];
    all_pieces &= ~SQUARE_BB[s];
    board[s] = 0;
}

PieceType Board::piece_on(Square s) const {
    return PieceType(board[s] & 7);
}
Color Board::color_on(Square s) const {
    return Color((board[s] >> 3) & 1);
}

bool Board::is_attacked(Color by, Square s, U64 occ) const {
    // Check pawn attacks
    if (pawn_attacks[~by][s] & pieces[by][PAWN]) return true;
    if (knight_attacks[s] & pieces[by][KNIGHT]) return true;
    if (king_attacks[s] & pieces[by][KING]) return true;
    if (bishop_attack(s, occ) & (pieces[by][BISHOP] | pieces[by][QUEEN])) return true;
    if (rook_attack(s, occ) & (pieces[by][ROOK] | pieces[by][QUEEN])) return true;
    return false;
}

U64 Board::attacks_to(Square s, U64 occ, Color by) const {
    U64 result = 0;
    result |= pawn_attacks[~by][s] & pieces[by][PAWN];
    result |= knight_attacks[s] & pieces[by][KNIGHT];
    result |= king_attacks[s] & pieces[by][KING];
    result |= bishop_attack(s, occ) & (pieces[by][BISHOP] | pieces[by][QUEEN]);
    result |= rook_attack(s, occ) & (pieces[by][ROOK] | pieces[by][QUEEN]);
    return result;
}

bool Board::is_check() const {
    return is_attacked(~side_to_move, king_square(side_to_move), all_pieces);
}

// FEN parsing (supports Chess960 / Shredder-FEN)
void Board::set_fen(const string& fen) {
    clear();
    istringstream iss(fen);
    string board_str, side, castling, ep;
    int halfmove = 0, fullmove = 1;
    iss >> board_str >> side >> castling >> ep >> halfmove >> fullmove;

    // Parse board
    int file = 0, rank = 7;
    for (char ch : board_str) {
        if (ch == '/') { file = 0; --rank; continue; }
        if (isdigit(ch)) { file += ch - '0'; continue; }
        Color c = isupper(ch) ? WHITE : BLACK;
        char lc = tolower(ch);
        PieceType pt;
        switch (lc) {
            case 'p': pt = PAWN; break;
            case 'n': pt = KNIGHT; break;
            case 'b': pt = BISHOP; break;
            case 'r': pt = ROOK; break;
            case 'q': pt = QUEEN; break;
            case 'k': pt = KING; break;
            default: pt = NO_PIECE_TYPE;
        }
        put_piece(pt, c, make_square(file, rank));
        ++file;
    }

    side_to_move = (side == "w") ? WHITE : BLACK;
    state.ep_sq = (ep == "-") ? NO_SQUARE : coord_to_square(ep);
    state.halfmove = halfmove;
    game_ply = 2 * (fullmove - 1) + (side_to_move == BLACK ? 1 : 0);

    // Castling rights: KQkq for standard, or ABCDEFGH/abcdefgh for Shredder-FEN
    state.castling = 0;
    for (int i = 0; i < 4; ++i) castle_rook_sq[i] = NO_SQUARE;

    if (castling != "-") {
        // Find king and rook positions for this FEN
        Square wking = NO_SQUARE, bking = NO_SQUARE;
        for (int s = 0; s < 64; ++s) {
            if (pieces[WHITE][KING] & SQUARE_BB[s]) wking = Square(s);
            if (pieces[BLACK][KING] & SQUARE_BB[s]) bking = Square(s);
        }
        for (char ch : castling) {
            if (ch == 'K') {
                state.castling |= WK;
                // Rook is on king-side: rightmost rook on rank 1
                U64 rooks = pieces[WHITE][ROOK] & RANK_BB[0];
                Square rsq = NO_SQUARE;
                for (int f = 7; f >= 0; --f)
                    if (rooks & SQUARE_BB[make_square(f, 0)]) { rsq = make_square(f, 0); break; }
                castle_rook_sq[0] = rsq;
            } else if (ch == 'Q') {
                state.castling |= WQ;
                U64 rooks = pieces[WHITE][ROOK] & RANK_BB[0];
                Square rsq = NO_SQUARE;
                for (int f = 0; f <= 7; ++f)
                    if (rooks & SQUARE_BB[make_square(f, 0)]) { rsq = make_square(f, 0); break; }
                castle_rook_sq[1] = rsq;
            } else if (ch == 'k') {
                state.castling |= BK;
                U64 rooks = pieces[BLACK][ROOK] & RANK_BB[7];
                Square rsq = NO_SQUARE;
                for (int f = 7; f >= 0; --f)
                    if (rooks & SQUARE_BB[make_square(f, 7)]) { rsq = make_square(f, 7); break; }
                castle_rook_sq[2] = rsq;
            } else if (ch == 'q') {
                state.castling |= BQ;
                U64 rooks = pieces[BLACK][ROOK] & RANK_BB[7];
                Square rsq = NO_SQUARE;
                for (int f = 0; f <= 7; ++f)
                    if (rooks & SQUARE_BB[make_square(f, 7)]) { rsq = make_square(f, 7); break; }
                castle_rook_sq[3] = rsq;
            } else if (isupper(ch)) {
                // Chess960: file letter A-H for white rook
                int rook_file = ch - 'A';
                Square rsq = make_square(rook_file, 0);
                // Determine if kingside or queenside by king position
                int king_file = file_of(wking);
                if (rook_file > king_file) { state.castling |= WK; castle_rook_sq[0] = rsq; }
                else { state.castling |= WQ; castle_rook_sq[1] = rsq; }
            } else if (islower(ch)) {
                int rook_file = ch - 'a';
                Square rsq = make_square(rook_file, 7);
                int king_file = file_of(bking);
                if (rook_file > king_file) { state.castling |= BK; castle_rook_sq[2] = rsq; }
                else { state.castling |= BQ; castle_rook_sq[3] = rsq; }
            }
        }
    }

    // Compute Zobrist hash
    state.zobrist = 0;
    state.pawn_hash = 0;
    state.material_hash = 0;
    for (int s = 0; s < 64; ++s) {
        PieceType pt = piece_on(Square(s));
        if (pt == NO_PIECE_TYPE) continue;
        Color c = color_on(Square(s));
        state.zobrist ^= Zob.psq[pt][c][s];
        if (pt == PAWN) state.pawn_hash ^= Zob.psq[pt][c][s];
        state.material_hash ^= Zob.psq[pt][c][s];
    }
    state.zobrist ^= Zob.castling[state.castling];
    if (state.ep_sq != NO_SQUARE)
        state.zobrist ^= Zob.ep_square[state.ep_sq];
    if (side_to_move == BLACK)
        state.zobrist ^= Zob.side_to_move;
}

string Board::fen(bool f_chess960) const {
    ostringstream os;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Square s = make_square(f, r);
            PieceType pt = piece_on(s);
            if (pt == NO_PIECE_TYPE) { ++empty; continue; }
            if (empty) { os << empty; empty = 0; }
            char c;
            switch (pt) {
                case PAWN: c='p'; break;
                case KNIGHT: c='n'; break;
                case BISHOP: c='b'; break;
                case ROOK: c='r'; break;
                case QUEEN: c='q'; break;
                case KING: c='k'; break;
                default: c='?';
            }
            os << (color_on(s) == WHITE ? (char)toupper(c) : c);
        }
        if (empty) os << empty;
        if (r > 0) os << '/';
    }
    os << ' ' << (side_to_move == WHITE ? 'w' : 'b') << ' ';
    // Castling
    if (state.castling == 0) {
        os << '-';
    } else if (f_chess960) {
        // Shredder-FEN: use letter of rook file
        if (state.castling & WK) os << (char)('A' + file_of(castle_rook_sq[0]));
        if (state.castling & WQ) os << (char)('A' + file_of(castle_rook_sq[1]));
        if (state.castling & BK) os << (char)('a' + file_of(castle_rook_sq[2]));
        if (state.castling & BQ) os << (char)('a' + file_of(castle_rook_sq[3]));
    } else {
        if (state.castling & WK) os << 'K';
        if (state.castling & WQ) os << 'Q';
        if (state.castling & BK) os << 'k';
        if (state.castling & BQ) os << 'q';
    }
    os << ' ' << (state.ep_sq == NO_SQUARE ? "-" : SQ_TO_COORD[state.ep_sq]);
    os << ' ' << (int)state.halfmove << ' ' << (game_ply / 2 + 1);
    return os.str();
}

void Board::do_move(Move m, StateInfo& new_state) {
    // Save the full current state into new_state for undo.
    // new_state keeps ALL old values (zobrist, castling, ep, halfmove, etc.).
    new_state = state;
    new_state.move = m;
    new_state.captured_piece = NO_PIECE_TYPE;
    new_state.captured_pt = NO_PIECE_TYPE;
    new_state.rook_from = NO_SQUARE;
    new_state.rook_to = NO_SQUARE;
    new_state.static_eval = 0;
    new_state.plies_from_null = state.plies_from_null + 1;

    Color us = side_to_move;
    Color them = ~us;
    Square from = m.from_sq();
    Square to = m.to_sq();
    PieceType pt = piece_on(from);
    PieceType captured = piece_on(to);

    new_state.captured_pt = captured;
    bool ep = m.is_ep();
    bool castle = m.is_castle();
    bool promo = m.is_promo();

    auto xor_piece = [&](PieceType p, Color c, Square s) {
        state.zobrist       ^= Zob.psq[p][c][s];
        if (p == PAWN) state.pawn_hash ^= Zob.psq[p][c][s];
        state.material_hash ^= Zob.psq[p][c][s];
    };

    // Remove captured piece (normal captures; en passant handled separately)
    if (captured != NO_PIECE_TYPE && !castle) {
        Square cap_sq = to;
        xor_piece(captured, them, cap_sq);
        remove_piece(cap_sq);
        new_state.captured_piece = true;
    }

    Square actual_rook_from = NO_SQUARE, actual_rook_to = NO_SQUARE;

    if (castle) {
        bool kingside;
        Square rook_from_sq;
        if (chess960) {
            rook_from_sq = to;
            kingside = file_of(to) > file_of(from);
        } else {
            kingside = file_of(to) > file_of(from);
            rook_from_sq = kingside ? make_square(7, rank_of(from)) : make_square(0, rank_of(from));
        }
        Square actual_king_to = make_square(kingside ? 6 : 2, rank_of(from));
        actual_rook_to = make_square(kingside ? 5 : 3, rank_of(from));
        actual_rook_from = rook_from_sq;
        new_state.rook_from = actual_rook_from;
        new_state.rook_to   = actual_rook_to;

        // Remove king and rook from old squares
        xor_piece(KING, us, from);
        xor_piece(ROOK, us, rook_from_sq);
        remove_piece(from);
        remove_piece(rook_from_sq);
        // Place at new squares
        put_piece(KING, us, actual_king_to);
        put_piece(ROOK, us, actual_rook_to);
        xor_piece(KING, us, actual_king_to);
        xor_piece(ROOK, us, actual_rook_to);
    } else {
        PieceType new_pt = promo ? m.promotion() : pt;
        xor_piece(pt, us, from);
        remove_piece(from);
        put_piece(new_pt, us, to);
        xor_piece(new_pt, us, to);
    }

    // En passant capture
    if (ep) {
        Square cap_sq = make_square(file_of(to), rank_of(from));
        xor_piece(PAWN, them, cap_sq);
        remove_piece(cap_sq);
        new_state.captured_piece = true;
        new_state.captured_pt = PAWN;
    }

    // Update castling rights (modify state.castling directly)
    U8 old_castling = state.castling;
    if (pt == KING) {
        if (us == WHITE) state.castling &= U8(~(WK | WQ));
        else             state.castling &= U8(~(BK | BQ));
    }
    if (pt == ROOK) {
        for (int i = 0; i < 4; ++i) {
            if (castle_rook_sq[i] == from) {
                state.castling &= U8(~(1 << i));
                castle_rook_sq[i] = NO_SQUARE;
            }
        }
    }
    // If our rook was the one that moved during castling, clear its right
    if (castle) {
        for (int i = 0; i < 4; ++i) {
            if (castle_rook_sq[i] == actual_rook_from) {
                state.castling &= U8(~(1 << i));
                castle_rook_sq[i] = NO_SQUARE;
            }
        }
    }
    // If a rook was captured on its home square
    for (int i = 0; i < 4; ++i) {
        Square rs = castle_rook_sq[i];
        if (rs == NO_SQUARE) continue;
        Color rook_color = (i < 2) ? WHITE : BLACK;
        if (!(pieces[rook_color][ROOK] & SQUARE_BB[rs])) {
            state.castling &= U8(~(1 << i));
            castle_rook_sq[i] = NO_SQUARE;
        }
    }

    // Update en passant square
    if (state.ep_sq != NO_SQUARE)
        state.zobrist ^= Zob.ep_square[state.ep_sq];
    state.ep_sq = NO_SQUARE;
    if (pt == PAWN && abs(rank_of(to) - rank_of(from)) == 2) {
        Square ep_candidate = make_square(file_of(from), (rank_of(from) + rank_of(to)) / 2);
        if (pawn_attacks[us][ep_candidate] & pieces[them][PAWN]) {
            state.ep_sq = ep_candidate;
            state.zobrist ^= Zob.ep_square[state.ep_sq];
        }
    }

    // Update castling zobrist if changed
    if (state.castling != old_castling) {
        state.zobrist ^= Zob.castling[old_castling];
        state.zobrist ^= Zob.castling[state.castling];
    }

    // Halfmove clock
    if (pt == PAWN || (captured != NO_PIECE_TYPE && !castle) || ep)
        state.halfmove = 0;
    else
        state.halfmove++;

    // Flip side
    side_to_move = ~side_to_move;
    state.zobrist ^= Zob.side_to_move;

    new_state.in_check = is_check();
    game_ply++;
}

void Board::undo_move(Move m, const StateInfo& old_state) {
    game_ply--;
    side_to_move = ~side_to_move;
    state = old_state;

    Color us = side_to_move;
    Color them = ~us;
    Square from = m.from_sq();
    Square to = m.to_sq();
    bool ep = m.is_ep();
    bool castle = m.is_castle();
    bool promo = m.is_promo();

    // If castling: put king and rook back using saved original positions
    if (castle) {
        // In do_move we stored:
        //   new_state.rook_from = actual_rook_from (original rook square)
        //   new_state.rook_to   = actual_rook_to   (where rook moved to)
        // The king ended up at actual_king_to (g-file or c-file), we can compute from castling side.
        // Determine kingside: in chess960 'to' is rook square; in standard 'to' is g1/c1 (king target) or h1/a1.
        // Actually regardless, the king's destination is determined by rank: rank 'from'.
        // In do_move: actual_king_to = make_square(kingside ? 6 : 2, rank_of(from));
        // We need to know kingside. Let's derive from old_state.rook_to (file 5 = kingside, file 3 = queenside).
        bool kingside = (file_of(old_state.rook_to) == 5);
        Square king_orig = from;
        Square rook_orig = old_state.rook_from;
        Square king_final = make_square(kingside ? 6 : 2, rank_of(from));
        Square rook_final = old_state.rook_to;
        // Remove from final positions
        remove_piece(king_final);
        remove_piece(rook_final);
        // Put back at original positions
        put_piece(KING, us, king_orig);
        put_piece(ROOK, us, rook_orig);

        // Restore castle_rook_sq from old castling rights - recompute
        for (int i = 0; i < 4; ++i) castle_rook_sq[i] = NO_SQUARE;
        U8 cr = old_state.castling;
        Square wk = lsb(pieces[WHITE][KING]);
        Square bk = lsb(pieces[BLACK][KING]);
        auto find_rook = [&](Color c, bool ks) -> Square {
            int kf = file_of(c == WHITE ? wk : bk);
            U64 rooks = pieces[c][ROOK] & RANK_BB[(c == WHITE) ? 0 : 7];
            if (!rooks) return NO_SQUARE;
            Square best = NO_SQUARE;
            while (rooks) {
                Square rs = pop_lsb(rooks);
                if (ks && file_of(rs) > kf) { if (best == NO_SQUARE || file_of(rs) > file_of(best)) best = rs; }
                if (!ks && file_of(rs) < kf) { if (best == NO_SQUARE || file_of(rs) < file_of(best)) best = rs; }
            }
            return best;
        };
        if (cr & WK) castle_rook_sq[0] = find_rook(WHITE, true);
        if (cr & WQ) castle_rook_sq[1] = find_rook(WHITE, false);
        if (cr & BK) castle_rook_sq[2] = find_rook(BLACK, true);
        if (cr & BQ) castle_rook_sq[3] = find_rook(BLACK, false);
        return;
    }

    PieceType moved_pt = promo ? PAWN : piece_on(to);
    PieceType captured_pt = old_state.captured_pt;

    // Remove the piece from 'to'
    remove_piece(to);
    // Place back at 'from'
    put_piece(moved_pt, us, from);

    // Restore captured piece
    if (captured_pt != NO_PIECE_TYPE) {
        Square cap_sq;
        if (ep)
            cap_sq = make_square(file_of(to), rank_of(from));
        else
            cap_sq = to;
        put_piece(captured_pt, them, cap_sq);
    }

    // Restore castle_rook_sq from state? We need to restore them properly.
    // Simpler approach: recompute castle_rook_sq based on castling rights and positions
    // But actually we should save them. For correctness, let's just recompute.
    // However a faster approach: save in StateInfo. For simplicity we'll reinitialize.
    // Actually, let's recompute from castling flags.
    // Find current rooks:
    if (state.castling & WK) {
        U64 rooks = pieces[WHITE][ROOK] & RANK_BB[0];
        // Find the rightmost rook that's left of/right of king
        Square wk = lsb(pieces[WHITE][KING]);
        for (int f = 7; f > file_of(wk); --f)
            if (rooks & SQUARE_BB[make_square(f, 0)]) { castle_rook_sq[0] = make_square(f, 0); break; }
    } else castle_rook_sq[0] = NO_SQUARE;
    if (state.castling & WQ) {
        Square wk = lsb(pieces[WHITE][KING]);
        U64 rooks = pieces[WHITE][ROOK] & RANK_BB[0];
        for (int f = 0; f < file_of(wk); ++f)
            if (rooks & SQUARE_BB[make_square(f, 0)]) { castle_rook_sq[1] = make_square(f, 0); break; }
    } else castle_rook_sq[1] = NO_SQUARE;
    if (state.castling & BK) {
        Square bk = lsb(pieces[BLACK][KING]);
        U64 rooks = pieces[BLACK][ROOK] & RANK_BB[7];
        for (int f = 7; f > file_of(bk); --f)
            if (rooks & SQUARE_BB[make_square(f, 7)]) { castle_rook_sq[2] = make_square(f, 7); break; }
    } else castle_rook_sq[2] = NO_SQUARE;
    if (state.castling & BQ) {
        Square bk = lsb(pieces[BLACK][KING]);
        U64 rooks = pieces[BLACK][ROOK] & RANK_BB[7];
        for (int f = 0; f < file_of(bk); ++f)
            if (rooks & SQUARE_BB[make_square(f, 7)]) { castle_rook_sq[3] = make_square(f, 7); break; }
    } else castle_rook_sq[3] = NO_SQUARE;
}

void Board::do_null_move(StateInfo& new_state) {
    // Save old state for undo
    new_state = state;
    new_state.move = NO_MOVE;
    new_state.captured_piece = NO_PIECE_TYPE;
    new_state.captured_pt = NO_PIECE_TYPE;
    new_state.static_eval = 0;
    new_state.plies_from_null = 0;
    // new_state keeps old zobrist, castling, ep, etc.

    if (state.ep_sq != NO_SQUARE) {
        state.zobrist ^= Zob.ep_square[state.ep_sq];
        state.ep_sq = NO_SQUARE;
    }
    side_to_move = ~side_to_move;
    state.zobrist ^= Zob.side_to_move;
    state.halfmove++;
}

void Board::undo_null_move(const StateInfo& old_state) {
    state = old_state;
    side_to_move = ~side_to_move;
}

bool Board::is_capture(Move m) const {
    if (m.is_castle()) return false;
    if (m.is_ep()) return true;
    PieceType captured = piece_on(m.to_sq());
    return captured != NO_PIECE_TYPE && color_on(m.to_sq()) != side_to_move;
}
bool Board::is_tactical(Move m) const {
    return is_capture(m) || m.is_promo();
}

// SEE (Static Exchange Evaluation)
static const int SEE_VAL[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 900, 0};

I32 Board::see(Move m) const {
    Square from = m.from_sq();
    Square to = m.to_sq();
    if (m.is_ep()) return 100;
    if (m.is_castle()) return 0;

    U64 occ = all_pieces;
    I32 gain[32];
    int d = 0;
    PieceType attacker = piece_on(from);
    PieceType captured = piece_on(to);

    if (m.is_promo()) {
        gain[0] = SEE_VAL[captured] - SEE_VAL[PAWN] + SEE_VAL[m.promotion()];
        attacker = m.promotion();
    } else {
        gain[0] = SEE_VAL[captured];
    }
    occ ^= SQUARE_BB[from];
    if (m.is_promo()) {
        // Replace pawn with promoted piece
        // (attacker is now the promoted piece, but occ no longer has the pawn)
    }

    U64 attackers = attackers_to(to, occ) & occ;
    Color side = ~color_on(from);
    U64 bishops = pieces[WHITE][BISHOP] | pieces[BLACK][BISHOP] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN];
    U64 rooks   = pieces[WHITE][ROOK]   | pieces[BLACK][ROOK]   | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN];
    PieceType last_attacker = attacker;

    while (true) {
        // Find least valuable attacker of side to move (only exact piece types, not queens at lower values)
        U64 pt_bb = 0;
        PieceType pt;
        for (pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
            U64 pieces_of_type = 0;
            switch (pt) {
                case PAWN:
                    pieces_of_type = pawn_attacks[~side][to] & pieces[side][PAWN]; break;
                case KNIGHT:
                    pieces_of_type = knight_attacks[to] & pieces[side][KNIGHT]; break;
                case BISHOP:
                    pieces_of_type = bishop_attack(to, occ) & pieces[side][BISHOP]; break;
                case ROOK:
                    pieces_of_type = rook_attack(to, occ) & pieces[side][ROOK]; break;
                case QUEEN:
                    pieces_of_type = queen_attack(to, occ) & pieces[side][QUEEN]; break;
                case KING:
                    pieces_of_type = king_attacks[to] & pieces[side][KING]; break;
                default: break;
            }
            pt_bb = pieces_of_type & occ;
            if (pt_bb) break;
        }
        if (pt > KING) break;
        if (pt == KING && (attackers_to(to, occ) & by_color[~side])) break;

        d++;
        Square atk_sq = lsb(pt_bb);
        occ ^= SQUARE_BB[atk_sq];
        // Recalculate all attackers (catches discovered attacks)
        attackers = 0;
        if (bishop_attack(to, occ) & (bishops)) attackers |= bishop_attack(to, occ) & occ;
        if (rook_attack(to, occ)   & (rooks))   attackers |= rook_attack(to, occ)   & occ;
        attackers |= knight_attacks[to] & occ;
        attackers |= king_attacks[to] & occ;
        attackers |= pawn_attacks[WHITE][to] & pieces[BLACK][PAWN] & occ;
        attackers |= pawn_attacks[BLACK][to] & pieces[WHITE][PAWN] & occ;
        gain[d] = SEE_VAL[last_attacker] - gain[d-1];
        last_attacker = pt;
        side = ~side;
    }
    while (--d > 0)
        gain[d-1] = -max(-gain[d-1], -gain[d]);
    return gain[0];
}

// ============================================================
//  MOVE GENERATION
// ============================================================

enum GenType { LEGAL, CAPTURES, QUIETS, EVASIONS };

struct MoveList {
    Move moves[256];
    int scores[256];
    int count = 0;
    void add(Move m) { moves[count++] = m; }
    Move& operator[](int i) { return moves[i]; }
    const Move& operator[](int i) const { return moves[i]; }
    int size() const { return count; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
};

template<GenType GT>
void generate_moves(const Board& b, MoveList& ml) {
    Color us = b.side_to_move;
    Color them = ~us;
    U64 our_pieces = b.by_color[us];
    U64 their_pieces = b.by_color[them];
    U64 occ = b.all_pieces;
    U64 empty = ~occ;
    Square ksq = b.king_square(us);
    U64 checkers = b.attacks_to(ksq, occ, them);
    int num_checkers = popcount(checkers);
    bool in_check = num_checkers > 0;

    // For evasions in double check, only king moves are allowed
    if (GT == LEGAL && in_check && num_checkers == 2) {
        // Only generate king moves
        U64 king_moves_bb = king_attacks[ksq] & ~our_pieces;
        // We need to filter squares not attacked by enemy
        while (king_moves_bb) {
            Square s = pop_lsb(king_moves_bb);
            if (!b.is_attacked(them, s, occ ^ SQUARE_BB[ksq])) {
                if (b.piece_on(s) != NO_PIECE_TYPE)
                    ml.add(Move(ksq, s, NORMAL));
                else
                    ml.add(Move(ksq, s, NORMAL));
            }
        }
        return;
    }

    // Targets for non-king moves: must resolve check
    U64 target_mask;
    if (in_check && num_checkers == 1) {
        // Must capture checker or block (if slider)
        Square checker_sq = lsb(checkers);
        target_mask = checkers;
        PieceType checker_pt = b.piece_on(checker_sq);
        if (checker_pt == BISHOP || checker_pt == ROOK || checker_pt == QUEEN) {
            target_mask |= between_bb[ksq][checker_sq];
        }
    } else {
        target_mask = ~(U64)0;
    }

    // Pawn moves
    {
        U64 pawns = b.pieces[us][PAWN];
        int up = (us == WHITE) ? 8 : -8;
        int promo_rank = (us == WHITE) ? 7 : 0;
        int start_rank = (us == WHITE) ? 1 : 6;
        Direction up_left  = (us == WHITE) ? NORTH_WEST : SOUTH_WEST;
        Direction up_right = (us == WHITE) ? NORTH_EAST : SOUTH_EAST;

        // Quiet pushes
        if (GT == LEGAL || GT == QUIETS) {
            U64 pushes = shift_bb(us == WHITE ? NORTH : SOUTH, pawns) & empty;
            U64 promo_pushes  = pushes & RANK_BB[promo_rank];
            U64 normal_pushes = pushes & ~RANK_BB[promo_rank];
            U64 double_pushes = shift_bb(us == WHITE ? NORTH : SOUTH, normal_pushes)
                              & empty & RANK_BB[start_rank + (us == WHITE ? 1 : -1)];

            while (normal_pushes) {
                Square to = pop_lsb(normal_pushes);
                Square from = Square(int(to) - up);
                if (in_check && !(SQUARE_BB[to] & target_mask)) continue;
                ml.add(Move(from, to, NORMAL));
            }
            while (promo_pushes) {
                Square to = pop_lsb(promo_pushes);
                Square from = Square(int(to) - up);
                if (in_check && !(SQUARE_BB[to] & target_mask)) continue;
                ml.add(Move(from, to, PROMOTION, QUEEN));
                ml.add(Move(from, to, PROMOTION, ROOK));
                ml.add(Move(from, to, PROMOTION, BISHOP));
                ml.add(Move(from, to, PROMOTION, KNIGHT));
            }
            while (double_pushes) {
                Square to = pop_lsb(double_pushes);
                Square from = Square(int(to) - 2 * up);
                if (in_check && !(SQUARE_BB[to] & target_mask)) continue;
                ml.add(Move(from, to, NORMAL));
            }
        }

        // Captures (including capture-promotions)
        U64 left_caps  = shift_bb(up_left,  pawns) & their_pieces;
        U64 right_caps = shift_bb(up_right, pawns) & their_pieces;

        auto add_caps = [&](U64 caps, Direction dir_from_to) {
            while (caps) {
                Square to = pop_lsb(caps);
                Square from = Square(int(to) - int(dir_from_to));
                if (rank_of(to) == promo_rank) {
                    ml.add(Move(from, to, PROMOTION, QUEEN));
                    ml.add(Move(from, to, PROMOTION, ROOK));
                    ml.add(Move(from, to, PROMOTION, BISHOP));
                    ml.add(Move(from, to, PROMOTION, KNIGHT));
                } else {
                    ml.add(Move(from, to, NORMAL));
                }
            }
        };
        add_caps(left_caps, up_left);
        add_caps(right_caps, up_right);

        // En passant
        Square ep_sq = b.state.ep_sq;
        if (ep_sq != NO_SQUARE && (GT == LEGAL || GT == CAPTURES)) {
            U64 ep_caps = pawn_attacks[them][ep_sq] & pawns;
            while (ep_caps) {
                Square from = pop_lsb(ep_caps);
                Square to = ep_sq;
                if (in_check && !(SQUARE_BB[to] & target_mask) && !(SQUARE_BB[make_square(file_of(to), rank_of(from))] & checkers)) {
                    // Must be blocking or capturing the checker (EP captures the pawn behind)
                    // For ep, the captured pawn must be the checker or the move must block; but ep can't block a check from a piece
                    // that isn't the captured pawn.
                    // Simplified: only allow if the ep-captured pawn is the checker or check is along a different line.
                    // We'll just allow and rely on legality check after.
                }
                ml.add(Move(from, to, EN_PASSANT));
            }
        }
    }

    // Knights
    {
        U64 knights = b.pieces[us][KNIGHT];
        while (knights) {
            Square from = pop_lsb(knights);
            U64 attacks = knight_attacks[from] & ~our_pieces;
            if (GT == CAPTURES) attacks &= their_pieces;
            if (GT == QUIETS) attacks &= ~their_pieces;
            if (in_check) attacks &= target_mask;
            while (attacks) {
                Square to = pop_lsb(attacks);
                ml.add(Move(from, to, NORMAL));
            }
        }
    }

    // Bishops
    {
        U64 bishops = b.pieces[us][BISHOP];
        while (bishops) {
            Square from = pop_lsb(bishops);
            U64 attacks = bishop_attack(from, occ) & ~our_pieces;
            if (GT == CAPTURES) attacks &= their_pieces;
            if (GT == QUIETS) attacks &= ~their_pieces;
            if (in_check) attacks &= target_mask;
            while (attacks) {
                Square to = pop_lsb(attacks);
                ml.add(Move(from, to, NORMAL));
            }
        }
    }

    // Rooks
    {
        U64 rooks = b.pieces[us][ROOK];
        while (rooks) {
            Square from = pop_lsb(rooks);
            U64 attacks = rook_attack(from, occ) & ~our_pieces;
            if (GT == CAPTURES) attacks &= their_pieces;
            if (GT == QUIETS) attacks &= ~their_pieces;
            if (in_check) attacks &= target_mask;
            while (attacks) {
                Square to = pop_lsb(attacks);
                ml.add(Move(from, to, NORMAL));
            }
        }
    }

    // Queens
    {
        U64 queens = b.pieces[us][QUEEN];
        while (queens) {
            Square from = pop_lsb(queens);
            U64 attacks = queen_attack(from, occ) & ~our_pieces;
            if (GT == CAPTURES) attacks &= their_pieces;
            if (GT == QUIETS) attacks &= ~their_pieces;
            if (in_check) attacks &= target_mask;
            while (attacks) {
                Square to = pop_lsb(attacks);
                ml.add(Move(from, to, NORMAL));
            }
        }
    }

    // King moves (non-castling)
    {
        U64 attacks = king_attacks[ksq] & ~our_pieces;
        while (attacks) {
            Square to = pop_lsb(attacks);
            // Must not move into check
            // Temporarily remove king from board to check
            U64 occ_without_king = occ & ~SQUARE_BB[ksq];
            if (!b.is_attacked(them, to, occ_without_king)) {
                ml.add(Move(ksq, to, NORMAL));
            }
        }
    }

    // Castling
    if ((GT == LEGAL || GT == QUIETS) && !in_check) {
        for (bool kingside : {true, false}) {
            if (!b.can_castle(us, kingside)) continue;
            // Determine rook square and king target
            Square rook_sq;
            int rook_idx = (us == WHITE ? 0 : 2) + (kingside ? 0 : 1);
            rook_sq = b.castle_rook_sq[rook_idx];
            if (rook_sq == NO_SQUARE) continue;
            int kr = rank_of(ksq);
            Square king_to = make_square(kingside ? 6 : 2, kr);
            Square rook_to = make_square(kingside ? 5 : 3, kr);

            // Check that king path is clear and not attacked
            bool king_path_clear = true;
            int kf = file_of(ksq);
            int step = kingside ? 1 : -1;
            int end_f = file_of(king_to);
            for (int f = kf; f != end_f + step; f += step) {
                Square s = make_square(f, kr);
                if (s != ksq && (occ & SQUARE_BB[s]) && s != rook_sq) { king_path_clear = false; break; }
            }
            // Also check the rook path
            int rf = file_of(rook_sq);
            int rstep = kingside ? -1 : 1;
            int rend_f = file_of(rook_to);
            for (int f = rf; f != rend_f + rstep; f += rstep) {
                Square s = make_square(f, kr);
                if (s != ksq && s != rook_sq && (occ & SQUARE_BB[s])) { king_path_clear = false; break; }
            }
            if (!king_path_clear) continue;

            // Check that king does not move through check
            bool king_safe = true;
            for (int f = kf; f != end_f + step; f += step) {
                Square s = make_square(f, kr);
                U64 occ_test = (occ & ~SQUARE_BB[ksq] & ~SQUARE_BB[rook_sq]) | SQUARE_BB[s];
                if (b.is_attacked(them, s, occ_test)) { king_safe = false; break; }
            }
            if (!king_safe) continue;

            // Encode castling move:
            // In standard UCI: e1g1 or e1c1
            // In Chess960 UCI: king square to rook square (e1h1 for example)
            Square uci_to;
            if (b.chess960) {
                uci_to = rook_sq;
            } else {
                uci_to = king_to;
            }
            ml.add(Move(ksq, uci_to, CASTLING));
        }
    }
}

// ============================================================
//  MOVE <-> UCI STRING
// ============================================================

string move_to_uci(Move m, bool chess960) {
    if (!m.is_ok()) return "0000";
    Square from = m.from_sq();
    Square to = m.to_sq();
    if (m.is_castle() && !chess960) {
        // Convert king-takes-rook to e1g1/e1c1
        bool kingside = file_of(to) > file_of(from) || to == G1 || to == G8;
        to = make_square(kingside ? 6 : 2, rank_of(from));
    }
    if (m.is_castle() && chess960) {
        // Already king-to-rook
    }
    string s = string(SQ_TO_COORD[from]) + SQ_TO_COORD[to];
    if (m.is_promo()) {
        s += "nbrq"[m.promotion() - KNIGHT];
    }
    return s;
}

Move move_from_uci(const string& uci, bool chess960);
Move move_from_uci(const string& uci, bool chess960, const Board& b);

Move move_from_uci(const string& uci, bool chess960) {
    // Basic: no board context; doesn't handle castling in chess960 from "e1h1" in standard
    Square from = coord_to_square(uci.substr(0, 2));
    Square to = coord_to_square(uci.substr(2, 2));
    PieceType promo = NO_PIECE_TYPE;
    if (uci.size() >= 5) {
        char pc = tolower(uci[4]);
        switch (pc) {
            case 'n': promo = KNIGHT; break;
            case 'b': promo = BISHOP; break;
            case 'r': promo = ROOK; break;
            case 'q': promo = QUEEN; break;
        }
    }
    if (promo != NO_PIECE_TYPE)
        return Move(from, to, PROMOTION, promo);
    return Move(from, to, NORMAL);
}

Move move_from_uci(const string& uci, bool chess960, const Board& b) {
    Square from = coord_to_square(uci.substr(0, 2));
    Square to = coord_to_square(uci.substr(2, 2));
    PieceType promo = NO_PIECE_TYPE;
    if (uci.size() >= 5) {
        char pc = tolower(uci[4]);
        switch (pc) {
            case 'n': promo = KNIGHT; break;
            case 'b': promo = BISHOP; break;
            case 'r': promo = ROOK; break;
            case 'q': promo = QUEEN; break;
        }
    }
    if (promo != NO_PIECE_TYPE)
        return Move(from, to, PROMOTION, promo);

    // Check for castling
    if (b.piece_on(from) == KING) {
        // In standard chess, castling is e1g1/e1c1
        // In chess960, castling is king captures rook
        bool is_castling = false;
        if (chess960) {
            if (b.piece_on(to) == ROOK && b.color_on(to) == b.side_to_move)
                is_castling = true;
        } else {
            if (from == E1 && (to == G1 || to == C1 || to == H1 || to == A1)) is_castling = true;
            if (from == E8 && (to == G8 || to == C8 || to == H8 || to == A8)) is_castling = true;
        }
        if (is_castling) {
            if (!chess960) {
                // Convert g1/c1 to king-captures-rook encoding: e1h1 or e1a1
                bool kingside = (file_of(to) == 6);
                to = make_square(kingside ? 7 : 0, rank_of(from));
            }
            return Move(from, to, CASTLING);
        }
    }

    // En passant?
    if (b.piece_on(from) == PAWN && to == b.state.ep_sq)
        return Move(from, to, EN_PASSANT);

    return Move(from, to, NORMAL);
}

// ============================================================
//  MOVE LEGALITY CHECK (post-generation filter)
// ============================================================

bool is_legal_move(const Board& b, Move m) {
    // Most moves are already pseudo-legal; verify king not in check after move.
    // For castling and ep we need special checks (already done during generation for castling).
    // Our generate_moves with LEGAL already filters some, but let's do a full check.
    if (m.is_castle()) return true; // already checked

    Board tmp = b;
    StateInfo si;
    tmp.do_move(m, si);
    // King of the side that moved should not be in check
    Color moved = b.side_to_move;
    return !tmp.is_attacked(~moved, tmp.king_square(moved), tmp.all_pieces);
}

// ============================================================
//  EVALUATION
// ============================================================

// PeSTO-like PST (Piece Square Tables) for MG/EG
// Tables from the PeSTO engine / Koivisto, simplified

struct Eval {
    int score;
    int mg;
    int eg;
};

const int PIECE_VALUE[PIECE_TYPE_NB] = { 0, 100, 320, 330, 500, 900, 0 };

// PeSTO tables (MG)
// Tables from Ronald de Man's PeSTO (as used in many engines)
// We'll embed them directly.

const I16 MG_PAWN[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     -6, -17,  -2, -10,  -5,   3, -10, -13,
    -10, -12,  -7,  -4,  -4,  -4,   3,  -7,
      5,  -2, -10,   0,   2,  -3,   3,   4,
      4,  14,   4,  14,  15,   8,  11,   9,
     -2,  0,   4,   8,  10,  17,  -7,   2,
    -10,  -4,  10,  14,  17,  22,   4, -19,
      0,   0,   0,   0,   0,   0,   0,   0
};
const I16 EG_PAWN[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
    -30, -13,  -4, -10,  -4,  -9, -17,  -7,
    -22,  -9,  -1,  -8,  -3,  -8,  -5, -21,
    -19,  -6,  11,   3,   6,  12, -13,  -8,
    -18,  -7,  13,  20,  24,  13,  -7, -15,
    -20,  -4,   4,  16,  17,   4,   0, -19,
     -8,  14,  16,  25,  33,  26,  12,  -9,
      0,   0,   0,   0,   0,   0,   0,   0
};
const I16 MG_KNIGHT[64] = {
   -64, -26, -30, -16, -16, -38, -14, -52,
    -27, -28,  -8,   1,  -8,  -7, -35, -19,
     -5,  16,  19,  22,  25,  24,  16,   4,
    -12,  16,  16,  24,  35,  27,  18,   1,
    -20,  12,  21,  33,  38,  24,  11,  -4,
    -18,  -2,  15,  13,  23,  21,   8,  -8,
    -20,  -7,  -3,   5,   6,   0, -12, -30,
    -24, -26, -16,  -9, -16, -24, -39, -36
};
const I16 EG_KNIGHT[64] = {
    -4, -10,  -8,  -6,  -6,  -8,  -8, -15,
    -4,  -4,   0,   0,   0,   0,  -8,  -4,
    -4,   0,   4,   6,   6,   4,   0,  -4,
    -6,   4,   6,  10,  10,   6,   2,  -4,
    -4,   2,   6,   8,   8,   6,   2,  -4,
    -4,   2,   4,   6,   6,   4,   2,  -6,
    -8,  -4,   0,   2,   2,   0,  -4,  -8,
   -14, -10,  -6,  -6,  -6,  -6, -10, -14
};
const I16 MG_BISHOP[64] = {
     2, -15, -17,  -3,  -4, -14, -19, -16,
    -9,  14,  -8,  -7,  -4,  -1,  13,  -5,
    -7,  21,   1,   6,   6,   4,  17,  -7,
    -9,  19,  15,  18,  16,  25,  16,  -5,
   -11,  14,  18,  18,  19,  21,  14, -10,
    -5,   6,   8,  14,  14,   8,   8,  -7,
    -7, -10,   4,  14,   9,  -2,  -7, -17,
     0,  -8, -13,  -8,  -8,  -6, -16,  -6
};
const I16 EG_BISHOP[64] = {
    -6,  -4,  -8, -14,  -8, -11,  -4,  -6,
    -5,   0,   0,  -4,  -4,  -4,   3,  -2,
    -6,   0,   4,   4,   4,   6,   0,  -7,
    -6,   0,   4,   8,   8,   6,   2,  -4,
    -4,   0,   6,   8,   8,   4,   0,  -6,
    -6,  -2,   3,   6,   6,   2,  -2,  -6,
    -5,  -4,  -2,  -2,  -2,  -2,  -6, -10,
    -4,  -6,  -8,  -4,  -4,  -8,  -8,  -8
};
const I16 MG_ROOK[64] = {
     4,   6,  -2,   0,   0,  -1,  -7,   4,
    -2,  13,   6,  14,  12,  11,  16,   2,
    -9,  -4,   2,  10,  17,   9,   3,  -7,
   -10,  -6,  -4,   5,   6,  -5,  -6, -10,
    -9,  -5,  -4,   1,   2, -10,  -3, -10,
    -9,  -6,  -7,  -4,  -4, -10,  -3,  -5,
    -4,   7,   4,  -7,  -2,  -8,  13,   8,
    -6,   4,   6,   4,   6,   4,   8,  -4
};
const I16 EG_ROOK[64] = {
    14,  10,  14,  14,  12,  10,  10,  12,
    14,  14,  14,  16,  14,  18,  14,  14,
     9,  12,  12,  12,  14,  14,  16,  16,
     6,   8,  10,  12,  12,  10,   8,   6,
     4,   6,   8,  10,  10,   8,   6,   4,
     4,   4,   6,   8,   8,   6,   4,   2,
     2,   4,   4,   6,   6,   4,   2,   0,
     8,   8,   8,   8,   8,   8,  12,  10
};
const I16 MG_QUEEN[64] = {
    -7,   0,  -7, -11,   2,  -9,   4,   0,
   -24, -19,  -7,   0,  -7,  -3, -23, -13,
    -2, -12,  -6,  -8,  -2,  10,   4,  -8,
    -4, -15,  -2,  -3,   8,   7,  -6,  -1,
     5,  16,  16,  18,  21,  28,  17,  13,
    -2,   7,  16,  16,  16,  16,  11,   7,
   -12,  -4,   6,  10,  10,   4,  -6, -11,
    -8,  -4, -12,  -6,  -5, -11, -15, -23
};
const I16 EG_QUEEN[64] = {
    -9,   0,   4,   4,   6,   6,   0,  -5,
    -9,   2,   8,  10,  12,  10,   4,   4,
    -7,   4,   8,  12,  12,  10,   4,   1,
    -7,   2,  10,  16,  18,  14,   8,   0,
    -5,   4,   8,  16,  18,  14,   8,   0,
    -7,   2,   8,  12,  14,  12,   4,   2,
    -5,   0,   4,  10,  10,   8,   0,  -5,
    -9,  -4,  -6,  -2,  -2,   4,   0,  -5
};
const I16 MG_KING[64] = {
     3,  11,   4,   4, -20, -12,  16,  13,
    -1, -28, -14, -30, -33, -34,  -8, -24,
    -50, -33, -40, -53, -51, -48, -22, -41,
    -27, -32, -44, -55, -45, -56, -32, -24,
    -18, -25, -36, -43, -43, -45, -28, -13,
     -8, -18, -26, -18, -20, -16,  16,  -1,
     12,   6, -20, -42,  -6,  12,  22,  10,
    -10,  28,   0, -20,  14,  22,  25,  -4
};
const I16 EG_KING[64] = {
   -70, -48, -36, -24, -24, -36, -48, -70,
   -48, -24,  -4,   2,   2,  -4, -24, -48,
   -36,  -4,  16,  24,  24,  16,  -4, -36,
   -24,   2,  24,  32,  32,  24,   2, -24,
   -24,   2,  24,  32,  32,  24,   2, -24,
   -36,  -4,  16,  24,  24,  16,  -4, -36,
   -48, -24,  -4,   2,   2,  -4, -24, -48,
   -70, -48, -36, -24, -24, -36, -48, -70
};

// Mirror for black: flip vertically
inline int flip_sq(int s) { return s ^ 56; }

const I16* MG_PST[PIECE_TYPE_NB] = { nullptr, MG_PAWN, MG_KNIGHT, MG_BISHOP, MG_ROOK, MG_QUEEN, MG_KING };
const I16* EG_PST[PIECE_TYPE_NB] = { nullptr, EG_PAWN, EG_KNIGHT, EG_BISHOP, EG_ROOK, EG_QUEEN, EG_KING };

// Evaluation weights
const int KING_SHIELD_PAWN_MG = 4;
const int KING_PAWN_GAP_MG = 8;
const int KING_OPEN_FILE_MG = 18;
const int BISHOP_PAIR_MG = 22;
const int BISHOP_PAIR_EG = 44;
const int ROOK_OPEN_FILE_MG = 20;
const int ROOK_OPEN_FILE_EG = 8;
const int ROOK_SEMI_OPEN_MG = 10;
const int ROOK_SEMI_OPEN_EG = 4;
const int ROOK_ON_SEVENTH_MG = 5;
const int ROOK_ON_SEVENTH_EG = 20;
const int DOUBLED_PAWN_MG = -5;
const int ISOLATED_PAWN_MG = -7;
const int ISOLATED_PAWN_EG = -8;
const int BACKWARD_PAWN_MG = -4;
const int BACKWARD_PAWN_EG = -6;
const int PASSED_PAWN_MG[8] = {0, 0, 10, 15, 20, 35, 60, 0};
const int PASSED_PAWN_EG[8] = {0, 10, 20, 40, 60, 90, 140, 0};
const int PROTECTED_PASSED_BONUS = 10;
const int MOBILITY_MG[PIECE_TYPE_NB] = {0, 0, 3, 3, 1, 0, 0};
const int MOBILITY_EG[PIECE_TYPE_NB] = {0, 0, 4, 4, 3, 2, 0};

struct EvalInfo {
    U64 pawn_attacks[COLOR_NB];
    U64 attacks_by[COLOR_NB][PIECE_TYPE_NB];
    U64 attacked[COLOR_NB];
    int king_attackers_count[COLOR_NB];
    int king_attack_value[COLOR_NB];
    int king_zone_attacks[COLOR_NB];
    U64 mobility_area[COLOR_NB];
};

int evaluate(const Board& b) {
    int mg[2] = {0, 0}, eg[2] = {0, 0};
    int phase = 0;
    EvalInfo ei{};

    // Initialize
    for (int c = 0; c < 2; ++c) {
        ei.pawn_attacks[c] = 0;
        for (int pt = PAWN; pt <= QUEEN; ++pt) ei.attacks_by[c][pt] = 0;
        ei.attacked[c] = 0;
        ei.king_attackers_count[c] = 0;
        ei.king_attack_value[c] = 0;
    }

    // PST and material
    for (int c = 0; c < 2; ++c) {
        for (int pt = PAWN; pt <= KING; ++pt) {
            U64 bb = b.pieces[c][pt];
            while (bb) {
                Square s = pop_lsb(bb);
                int ss = (c == WHITE) ? s : flip_sq(s);
                mg[c] += MG_PST[pt][ss];
                eg[c] += EG_PST[pt][ss];
                if (pt != KING)
                    phase += PIECE_VALUE[pt] / 32;
            }
        }
    }

    // Bishop pair bonus
    for (int c = 0; c < 2; ++c) {
        if (popcount(b.pieces[c][BISHOP]) >= 2) {
            mg[c] += BISHOP_PAIR_MG;
            eg[c] += BISHOP_PAIR_EG;
        }
    }

    // Pawn attacks
    for (int c = 0; c < 2; ++c) {
        U64 pawns = b.pieces[c][PAWN];
        ei.pawn_attacks[c] = shift_bb(c == WHITE ? NORTH_WEST : SOUTH_WEST, pawns)
                           | shift_bb(c == WHITE ? NORTH_EAST : SOUTH_EAST, pawns);
        ei.attacked[c] |= ei.pawn_attacks[c];
    }

    // Pawn structure
    for (int c = 0; c < 2; ++c) {
        U64 pawns = b.pieces[c][PAWN];
        U64 enemy_pawns = b.pieces[~c][PAWN];
        while (pawns) {
            Square s = pop_lsb(pawns);
            int f = file_of(s), r = rank_of(s);
            int ss = (c == WHITE) ? s : flip_sq(s);

            // Doubled pawn
            if (forward_ranks_bb[c][r] & b.pieces[c][PAWN] & FILE_BB[f])
                mg[c] += DOUBLED_PAWN_MG;

            // Isolated
            if (!(adjacent_files_bb[f] & b.pieces[c][PAWN])) {
                mg[c] += ISOLATED_PAWN_MG;
                eg[c] += ISOLATED_PAWN_EG;
            } else {
                // Backward: check if pawn is unsupported and can't advance safely
                U64 behind = forward_ranks_bb[~c][r] & b.pieces[c][PAWN] & (FILE_BB[f] | adjacent_files_bb[f]);
                if (!behind) {
                    // Check if square in front is attacked by enemy pawn
                    Square front_sq = s + (c == WHITE ? NORTH : SOUTH);
                    if (front_sq >= 0 && front_sq < 64) {
                        U64 stop = SQUARE_BB[front_sq];
                        U64 attacks_on_stop = shift_bb(c == WHITE ? SOUTH_WEST : NORTH_WEST, enemy_pawns & stop) | 0;
                        // Simplified backward detection:
                        if (!(b.pieces[c][PAWN] & adjacent_files_bb[f] & forward_ranks_bb[c][r])) {
                            // potential backward, skip for simplicity
                            mg[c] += BACKWARD_PAWN_MG / 2;
                            eg[c] += BACKWARD_PAWN_EG / 2;
                        }
                    }
                }
            }

            // Passed pawn
            if (!(passed_pawn_mask[c][s] & enemy_pawns)) {
                mg[c] += PASSED_PAWN_MG[rank_of(ss)];
                eg[c] += PASSED_PAWN_EG[rank_of(ss)];
                // Protected passer
                if (ei.pawn_attacks[c] & SQUARE_BB[s]) {
                    mg[c] += PROTECTED_PASSED_BONUS;
                    eg[c] += PROTECTED_PASSED_BONUS;
                }
            }
        }
    }

    // Piece attacks and mobility
    for (int c = 0; c < 2; ++c) {
        for (int pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            U64 bb = b.pieces[c][pt];
            while (bb) {
                Square s = pop_lsb(bb);
                U64 atk = attacks_by(PieceType(pt), s, b.all_pieces);
                ei.attacks_by[c][pt] |= atk;
                ei.attacked[c] |= atk;

                // Mobility: count safe squares (not attacked by enemy pawns, not our pieces)
                U64 safe = atk & ~b.by_color[c] & ~ei.pawn_attacks[~c];
                int mob = popcount(safe);
                // Also count moves that attack enemy pieces
                mg[c] += mob * MOBILITY_MG[pt];
                eg[c] += mob * MOBILITY_EG[pt];

                // Rook on open/semi-open file
                if (pt == ROOK) {
                    bool own_pawn = b.pieces[c][PAWN] & FILE_BB[file_of(s)];
                    bool enemy_pawn_file = b.pieces[~c][PAWN] & FILE_BB[file_of(s)];
                    if (!own_pawn && !enemy_pawn_file) {
                        mg[c] += ROOK_OPEN_FILE_MG;
                        eg[c] += ROOK_OPEN_FILE_EG;
                    } else if (!own_pawn) {
                        mg[c] += ROOK_SEMI_OPEN_MG;
                        eg[c] += ROOK_SEMI_OPEN_EG;
                    }
                    // Rook on 7th rank (for white, or 2nd for black relative)
                    int rr = (c == WHITE) ? rank_of(s) : 7 - rank_of(s);
                    if (rr == 6) {
                        bool enemy_king_on_back_rank = (b.pieces[~c][KING] & RANK_BB[(c == WHITE) ? 7 : 0]) != 0;
                        mg[c] += ROOK_ON_SEVENTH_MG;
                        eg[c] += ROOK_ON_SEVENTH_EG;
                    }
                }
            }
        }
    }

    // King safety
    for (int c = 0; c < 2; ++c) {
        Square ksq = b.king_square(c);
        U64 kzone = king_zone[ksq];
        int shield_pawns = 0;
        int own_pawns = 0;
        // Check pawn shield
        int kf = file_of(ksq), kr = rank_of(ksq);
        for (int df = -1; df <= 1; ++df) {
            int nf = kf + df;
            if (nf < 0 || nf > 7) continue;
            for (int dr = 1; dr <= 2; ++dr) {
                int nr = kr + (c == WHITE ? dr : -dr);
                if (nr < 0 || nr > 7) continue;
                if (b.pieces[c][PAWN] & SQUARE_BB[make_square(nf, nr)])
                    shield_pawns++;
            }
        }
        // Penalty for missing shield pawns in front
        mg[c] -= (8 - shield_pawns) * KING_SHIELD_PAWN_MG;

        // Open/half-open file penalty near king
        for (int df = -1; df <= 1; ++df) {
            int nf = kf + df;
            if (nf < 0 || nf > 7) continue;
            bool own_pawn_f = (b.pieces[c][PAWN] & FILE_BB[nf]) != 0;
            bool enemy_pawn_f = (b.pieces[~c][PAWN] & FILE_BB[nf]) != 0;
            if (!own_pawn_f) {
                mg[c] -= enemy_pawn_f ? KING_OPEN_FILE_MG / 2 : KING_OPEN_FILE_MG;
            }
        }

        // King zone attack count
        int attack_units = 0;
        U64 enemy_attacks_zone = ei.attacked[~c] & kzone;
        int nz = popcount(enemy_attacks_zone);
        // Count attackers
        int attacker_count = 0;
        for (int pt = KNIGHT; pt <= QUEEN; ++pt) {
            if (ei.attacks_by[~c][pt] & kzone) {
                attacker_count++;
                attack_units += (pt == QUEEN) ? 4 : (pt == ROOK) ? 3 : (pt == BISHOP) ? 2 : 1;
            }
        }
        // Non-linear king safety penalty
        if (attacker_count >= 2) {
            int penalty = attack_units * nz * 2;
            if (penalty > 200) penalty = 200;
            mg[c] -= penalty;
        }
    }

    // Tempo
    mg[b.side_to_move] += 10;

    // Tapered eval
    phase = min(phase, 24);
    int score = (mg[WHITE] - mg[BLACK]) * phase + (eg[WHITE] - eg[BLACK]) * (24 - phase);
    score /= 24;
    if (b.side_to_move == BLACK) score = -score;
    return score;
}

// ============================================================
//  SEARCH
// ============================================================

const int MAX_PLY = 128;
const int INF = 32000;
const int MATE = 30000;
const int MATE_IN_MAX = MATE - MAX_PLY;

enum Bound { BOUND_NONE, BOUND_UPPER, BOUND_LOWER, BOUND_EXACT };

struct TTEntry {
    U64 key = 0;
    I16 depth = 0;
    I16 score = 0;
    Move move = NO_MOVE;
    U8 bound = BOUND_NONE;
    U8 generation = 0;
    I16 static_eval = 0;
};

struct TranspositionTable {
    vector<TTEntry> table;
    U8 generation = 0;
    size_t size_mb = 16;

    void resize(size_t mb) {
        size_mb = mb;
        size_t count = (mb * 1024 * 1024) / sizeof(TTEntry);
        table.resize(count);
        clear();
    }
    void clear() {
        memset(table.data(), 0, table.size() * sizeof(TTEntry));
    }
    void new_search() {
        generation += 2; // increment by 2 so odd means used
    }
    TTEntry* probe(U64 key, bool& hit) {
        size_t idx = key % table.size();
        TTEntry* e = &table[idx];
        if (e->key == key) {
            hit = true;
            e->generation = generation | 1;
            return e;
        }
        hit = false;
        return e;
    }
    void store(U64 key, int depth, int score, Bound bound, Move m, int static_eval) {
        size_t idx = key % table.size();
        TTEntry& e = table[idx];
        // Replacement scheme: prefer deeper and current generation
        if (e.key != key
            || (bound & 1) // exact
            || depth + 4 > e.depth - 2 * (generation != (e.generation & ~1)))
        {
            if (m.is_ok() || e.key != key)
                e.move = m;
            if (bound == BOUND_EXACT || e.key != key || (int)e.depth <= depth + 2) {
                e.key = key;
                e.depth = depth;
                e.score = score;
                e.bound = bound;
                e.generation = generation | 1;
                e.static_eval = static_eval;
            }
        }
    }
    I32 score_to_tt(I32 s, int ply) const {
        if (s >= MATE_IN_MAX) s += ply;
        else if (s <= -MATE_IN_MAX) s -= ply;
        return s;
    }
    I32 score_from_tt(I32 s, int ply) const {
        if (s >= MATE_IN_MAX) s -= ply;
        else if (s <= -MATE_IN_MAX) s += ply;
        return s;
    }
} TT;

// Move ordering heuristics
struct SearchData {
    Move killers[MAX_PLY][2];
    Move counter_moves[COLOR_NB][64][64]; // [prev_color][prev_from][prev_to]
    I16 history[COLOR_NB][64][64]; // [color][from][to]
    I16 cap_history[PIECE_TYPE_NB][64][PIECE_TYPE_NB]; // [piece][to][captured]

    void clear() {
        memset(killers, 0, sizeof(killers));
        memset(counter_moves, 0, sizeof(counter_moves));
        memset(history, 0, sizeof(history));
        memset(cap_history, 0, sizeof(cap_history));
    }
} sd;

// LMR table
int lmr_table[MAX_PLY][64];

void init_lmr() {
    for (int d = 1; d < MAX_PLY; ++d)
        for (int mc = 1; mc < 64; ++mc) {
            lmr_table[d][mc] = (int)(0.75 + log(d) * log(mc) / 2.25);
            if (d <= 2 && mc <= 4) lmr_table[d][mc] = 0;
            if (d <= 3 && mc <= 2) lmr_table[d][mc] = 0;
        }
}

// Time management
struct TimeMan {
    chrono::steady_clock::time_point start;
    I64 time_left = 0, inc = 0, movestogo = 0;
    I64 soft_limit = 0, hard_limit = 0;
    bool infinite = false, depth_limited = false;
    int max_depth = MAX_PLY;
    bool timeman_active = false;

    void init(I64 wtime, I64 btime, I64 winc, I64 binc, I64 movestogo_in, Color us, int move_overhead) {
        timeman_active = true;
        start = chrono::steady_clock::now();
        time_left = (us == WHITE) ? wtime : btime;
        inc = (us == WHITE) ? winc : binc;
        movestogo = movestogo_in;
        time_left = max<I64>(1, time_left - move_overhead);

        I64 base;
        if (movestogo > 0) {
            base = time_left / movestogo;
        } else {
            base = time_left / 30 + inc / 2;
        }
        base = min(base, (I64)(time_left * 0.8));
        soft_limit = base;
        hard_limit = min<I64>(time_left * 0.6, base * 6);
        if (movestogo > 0) hard_limit = min(hard_limit, time_left - 10);
    }
    I64 elapsed() const {
        return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - start).count();
    }
    bool time_passed_soft() const {
        if (infinite || depth_limited) return false;
        return elapsed() >= soft_limit;
    }
    bool time_passed_hard() const {
        if (infinite) return false;
        if (depth_limited) return false;
        return elapsed() >= hard_limit;
    }
    void adjust_for_stability(bool best_move_changed, int eval_drop) {
        if (best_move_changed || eval_drop > 30) {
            soft_limit *= 1.5;
        } else {
            soft_limit = (I64)(soft_limit * 0.8);
        }
        soft_limit = min(soft_limit, hard_limit);
    }
} tm;

atomic<bool> stop_flag(false);
atomic<bool> searching(false);
thread search_thread;

// Perft
U64 perft_nodes;
void perft(Board& b, int depth) {
    if (depth == 0) { perft_nodes++; return; }
    MoveList ml;
    generate_moves<LEGAL>(b, ml);
    StateInfo si;
    for (int i = 0; i < ml.size(); ++i) {
        // Check legality
        Board copy = b;
        StateInfo csi;
        copy.do_move(ml[i], csi);
        if (copy.is_attacked(b.side_to_move, copy.king_square(b.side_to_move), copy.all_pieces)) {
            // Skip illegal
            continue;
        }
        if (depth == 1) {
            perft_nodes++;
        } else {
            b.do_move(ml[i], si);
            perft(b, depth - 1);
            b.undo_move(ml[i], si);
        }
    }
}

// Debug perft with divide
void perft_divide(Board& b, int depth) {
    perft_nodes = 0;
    MoveList ml;
    generate_moves<LEGAL>(b, ml);
    StateInfo si;
    U64 total = 0;
    for (int i = 0; i < ml.size(); ++i) {
        // Check legality
        Board copy = b;
        StateInfo csi;
        copy.do_move(ml[i], csi);
        if (copy.is_attacked(b.side_to_move, copy.king_square(b.side_to_move), copy.all_pieces))
            continue;
        U64 before = perft_nodes;
        b.do_move(ml[i], si);
        if (depth == 1) {
            perft_nodes++;
        } else {
            perft(b, depth - 1);
        }
        b.undo_move(ml[i], si);
        U64 cnt = perft_nodes - before;
        cout << move_to_uci(ml[i], b.chess960) << ": " << cnt << endl;
        total += cnt;
    }
    cout << "\nNodes searched: " << total << endl;
}

// Root search helpers
Move pv_line[MAX_PLY][MAX_PLY];
int pv_length[MAX_PLY];
int root_depth;
I64 nodes_searched;
Move best_root_move;
I32 root_best_score;

// Options
int hash_mb = 16;
int move_overhead = 10;
bool uci_chess960 = false;
bool ponder_enabled = false;

// QSearch
I32 qsearch(Board& b, I32 alpha, I32 beta, int ply) {
    if ((nodes_searched & 1023) == 0 && stop_flag.load()) return 0;
    nodes_searched++;

    bool in_check = b.is_check();
    I32 stand_pat;
    if (in_check) stand_pat = -INF;
    else stand_pat = evaluate(b);

    if (stand_pat >= beta) return beta;
    if (alpha < stand_pat) alpha = stand_pat;

    MoveList ml;
    generate_moves<CAPTURES>(b, ml);
    // Also generate promotions? CAPTURES doesn't include non-capture promotions, but they're tactical.
    // Let's also generate promotions in qsearch via another list:
    // For simplicity, generate all LEGAL and filter.
    // Actually let's generate captures and promotions separately.
    {
        // Add quiet queen promotions (capture promotions already generated by CAPTURES)
        Color us = b.side_to_move;
        U64 pawns = b.pieces[us][PAWN];
        U64 promo_pawns = pawns & RANK_BB[(us == WHITE) ? 6 : 1];
        U64 empty = ~b.all_pieces;
        while (promo_pawns) {
            Square from = pop_lsb(promo_pawns);
            Square to = from + (us == WHITE ? NORTH : SOUTH);
            if (empty & SQUARE_BB[to]) {
                ml.add(Move(from, to, PROMOTION, QUEEN));
            }
        }
    }

    // Score moves
    for (int i = 0; i < ml.size(); ++i) {
        Move m = ml[i];
        int score = 0;
        PieceType victim = m.is_ep() ? PAWN : b.piece_on(m.to_sq());
        PieceType attacker = b.piece_on(m.from_sq());
        if (victim != NO_PIECE_TYPE) {
            score = PIECE_VALUE[victim] * 8 - PIECE_VALUE[attacker] + sd.cap_history[attacker][m.to_sq()][victim];
        }
        if (m.is_promo()) score += PIECE_VALUE[m.promotion()];
        ml.scores[i] = score;
    }

    // Move picker loop
    for (int i = 0; i < ml.size(); ++i) {
        int best = i;
        for (int j = i + 1; j < ml.size(); ++j)
            if (ml.scores[j] > ml.scores[best]) best = j;
        swap(ml.moves[i], ml.moves[best]);
        swap(ml.scores[i], ml.scores[best]);
        Move m = ml[i];

        // Delta pruning
        if (!in_check && !m.is_promo() && !m.is_ep()) {
            PieceType captured = b.piece_on(m.to_sq());
            if (stand_pat + PIECE_VALUE[captured] + 200 < alpha)
                continue;
        }
        // SEE pruning for bad captures
        if (!in_check && !m.is_promo() && b.see(m) < 0) continue;

        // Legality check: make move then check
        StateInfo si;
        b.do_move(m, si);
        Color moved = ~b.side_to_move;
        if (b.is_attacked(~moved, b.king_square(moved), b.all_pieces)) {
            b.undo_move(m, si);
            continue;
        }
        I32 score = -qsearch(b, -beta, -alpha, ply + 1);
        b.undo_move(m, si);

        if (stop_flag.load()) return 0;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// Main negamax search
I32 search(Board& b, I32 alpha, I32 beta, int depth, int ply, bool cut_node, Move skip_move = NO_MOVE) {
    if (depth <= 0) return qsearch(b, alpha, beta, ply);

    if ((nodes_searched & 1023) == 0) {
        if (stop_flag.load() || tm.time_passed_hard()) return 0;
    }
    nodes_searched++;

    pv_length[ply] = ply;
    bool root = (ply == 0);
    bool in_check = b.is_check();
    Color us = b.side_to_move;
    I32 alpha_orig = alpha;

    // Mate distance pruning
    alpha = max(alpha, -MATE + ply);
    beta = min(beta, MATE - ply - 1);
    if (alpha >= beta) return alpha;

    // TT probe
    bool tt_hit = false;
    TTEntry* tte = TT.probe(b.state.zobrist, tt_hit);
    Move tt_move = NO_MOVE;
    I32 tt_score = 0;
    int tt_depth = 0;
    if (tt_hit) {
        tt_move = tte->move;
        tt_score = TT.score_from_tt(tte->score, ply);
        tt_depth = tte->depth;
        if (!root && tt_depth >= depth) {
            if (tte->bound == BOUND_EXACT) return tt_score;
            if (tte->bound == BOUND_LOWER) alpha = max(alpha, tt_score);
            else if (tte->bound == BOUND_UPPER) beta = min(beta, tt_score);
            if (alpha >= beta) return tt_score;
        }
    }

    I32 static_eval = 0;
    if (in_check) {
        static_eval = -INF + ply; // don't trust eval in check
    } else if (tt_hit) {
        static_eval = tte->static_eval;
        if (tte->bound == BOUND_EXACT) static_eval = tt_score;
        else if (tte->bound == BOUND_LOWER) static_eval = max(static_eval, tt_score);
        else if (tte->bound == BOUND_UPPER) static_eval = min(static_eval, tt_score);
    } else {
        static_eval = evaluate(b);
    }

    // Reverse Futility Pruning
    if (!root && !in_check && depth <= 6 && static_eval - 70 * depth >= beta) {
        return static_eval;
    }

    // Null Move Pruning
    if (!root && !in_check && depth >= 3 && b.has_non_pawn_material(us)
        && static_eval >= beta && b.state.plies_from_null > 0)
    {
        StateInfo nsi;
        b.do_null_move(nsi);
        int R = 3 + depth / 6;
        if (depth < 8) R -= 1;
        I32 null_score = -search(b, -beta, -beta + 1, depth - R, ply + 1, !cut_node);
        b.undo_null_move(nsi);
        if (stop_flag.load()) return 0;
        if (null_score >= beta) {
            if (null_score >= MATE_IN_MAX) null_score = beta;
            return null_score;
        }
    }

    MoveList ml;
    generate_moves<LEGAL>(b, ml);

    // Score moves
    Move prev_move = (ply > 0) ? NO_MOVE : NO_MOVE; // we can pass this but skip for simplicity

    for (int i = 0; i < ml.size(); ++i) {
        Move m = ml[i];
        int score;
        if (tt_move.is_ok() && m == tt_move) {
            score = 1 << 28;
        } else if (b.is_capture(m)) {
            PieceType victim = b.piece_on(m.to_sq());
            if (m.is_ep()) victim = PAWN;
            PieceType attacker = b.piece_on(m.from_sq());
            score = (1 << 22) + PIECE_VALUE[victim] * 8 - PIECE_VALUE[attacker] + sd.cap_history[attacker][m.to_sq()][victim];
        } else if (m.is_promo()) {
            score = (1 << 21) + PIECE_VALUE[m.promotion()];
        } else if (sd.killers[ply][0].is_ok() && m == sd.killers[ply][0]) {
            score = 1 << 20;
        } else if (sd.killers[ply][1].is_ok() && m == sd.killers[ply][1]) {
            score = (1 << 20) - 1;
        } else {
            score = sd.history[us][m.from_sq()][m.to_sq()];
        }
        ml.scores[i] = score;
    }

    Move best_move = NO_MOVE;
    I32 best_score = -INF;
    int moves_searched = 0;
    bool gave_pv = false;

    for (int i = 0; i < ml.size(); ++i) {
        int best_idx = i;
        for (int j = i + 1; j < ml.size(); ++j)
            if (ml.scores[j] > ml.scores[best_idx]) best_idx = j;
        swap(ml.moves[i], ml.moves[best_idx]);
        swap(ml.scores[i], ml.scores[best_idx]);
        Move m = ml[i];

        bool is_capture = b.is_capture(m) || m.is_promo();
        bool gives_check = false;

        // Late move pruning / futility pruning for quiet moves
        if (moves_searched > 0 && !in_check && !m.is_promo()) {
            // Futility pruning
            if (depth <= 4 && !is_capture && static_eval + 100 + 60 * depth < alpha) {
                continue;
            }
            // LMP: skip quiet moves late in the move list at low depths
            if (depth <= 4 && !is_capture && moves_searched > 3 + depth * depth) {
                continue;
            }
        }

        // SEE pruning for bad captures
        if (depth <= 6 && is_capture && !m.is_promo()) {
            I32 see_val;
            // Skip SEE on promos for now
            if (!m.is_promo()) {
                see_val = b.see(m);
                if (see_val < -20 * depth * depth) {
                    continue;
                }
            }
        }

        // Extensions
        int new_depth = depth - 1;
        StateInfo si;
        b.do_move(m, si);
        Color moved = us;
        bool illegal = b.is_attacked(~moved, b.king_square(moved), b.all_pieces);
        if (illegal) {
            b.undo_move(m, si);
            continue;
        }

        gives_check = b.is_check();
        if (gives_check) new_depth++;

        I32 score;
        bool do_full_search = true;

        // LMR
        int reduction = 0;
        if (!root && moves_searched >= 1 && depth >= 3 && !is_capture && !gives_check && !m.is_promo()) {
            reduction = lmr_table[depth][moves_searched];
            if (gave_pv) reduction = max(0, reduction - 1);
            if (cut_node) reduction++;
            if (abs(best_score) < MATE_IN_MAX && sd.history[us][m.from_sq()][m.to_sq()] < 0) reduction++;
            reduction = min(reduction, depth - 1);
            reduction = max(reduction, 0);
            if (reduction > 0) {
                int d = max(1, new_depth - reduction);
                score = -search(b, -(alpha + 1), -alpha, d, ply + 1, true);
                do_full_search = score > alpha;
            } else {
                do_full_search = true;
            }
        }

        if (do_full_search) {
            if (gave_pv && !root) {
                score = -search(b, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
                if (score > alpha && score < beta)
                    score = -search(b, -beta, -alpha, new_depth, ply + 1, false);
            } else {
                score = -search(b, -beta, -alpha, new_depth, ply + 1, false);
            }
        }
        b.undo_move(m, si);

        if (stop_flag.load()) return 0;

        moves_searched++;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                gave_pv = true;
                // Update PV
                pv_line[ply][ply] = m;
                for (int p = ply + 1; p < pv_length[ply + 1]; ++p)
                    pv_line[ply][p] = pv_line[ply + 1][p];
                pv_length[ply] = pv_length[ply + 1];

                if (alpha >= beta) {
                    // Beta cutoff
                    if (!is_capture) {
                        // Killers
                        if (sd.killers[ply][0] != m) {
                            sd.killers[ply][1] = sd.killers[ply][0];
                            sd.killers[ply][0] = m;
                        }
                        // History
                        int bonus = depth * depth;
                        sd.history[us][m.from_sq()][m.to_sq()] += bonus - sd.history[us][m.from_sq()][m.to_sq()] * abs(bonus) / 16384;
                    } else if (!m.is_promo()) {
                        // Capture history
                        PieceType attacker = b.piece_on(m.from_sq());
                        PieceType victim = b.piece_on(m.to_sq());
                        if (victim == NO_PIECE_TYPE) victim = PAWN;
                        int bonus = depth * depth;
                        sd.cap_history[attacker][m.to_sq()][victim] += bonus - sd.cap_history[attacker][m.to_sq()][victim] * abs(bonus) / 16384;
                    }
                    break;
                }
            }
        }
    }

    if (moves_searched == 0) {
        if (in_check) return -MATE + ply; // checkmate
        return 0; // stalemate
    }

    // TT store
    Bound bound;
    if (best_score <= alpha_orig) bound = BOUND_UPPER;
    else if (best_score >= beta) bound = BOUND_LOWER;
    else bound = BOUND_EXACT;

    TT.store(b.state.zobrist, depth, TT.score_to_tt(best_score, ply), bound, best_move, static_eval);

    return best_score;
}

void start_search(Board b, int max_depth, vector<Move> search_moves) {
    stop_flag.store(false);
    searching.store(true);
    TT.new_search();
    sd.clear();
    nodes_searched = 0;
    best_root_move = NO_MOVE;

    I32 best_score = -INF;
    Move best_move = NO_MOVE;
    I32 asp_alpha = -INF, asp_beta = INF;
    Move previous_best = NO_MOVE;
    int stable_iterations = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
        if (stop_flag.load()) break;

        I32 alpha, beta;
        if (depth > 4 && abs(best_score) < MATE_IN_MAX) {
            alpha = best_score - 25;
            beta = best_score + 25;
        } else {
            alpha = -INF;
            beta = INF;
        }

        int fail_high_count = 0;
        while (true) {
            if (stop_flag.load()) break;
            I32 score = search(b, alpha, beta, depth, 0, false);
            if (stop_flag.load()) break;

            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = max<int>(-INF, alpha - 25);
                fail_high_count = 0;
            } else if (score >= beta) {
                beta = min<int>(INF, beta + 25);
                fail_high_count++;
                if (fail_high_count > 3) { alpha = -INF; beta = INF; }
            } else {
                best_score = score;
                best_move = pv_line[0][0];
                break;
            }
        }

        if (stop_flag.load()) break;

        best_root_move = best_move;
        root_best_score = best_score;

        // Print info
        I64 nps = nodes_searched / max<I64>(1, tm.elapsed()) * 1000;
        string pv_str;
        for (int p = 0; p < pv_length[0]; ++p) {
            pv_str += " " + move_to_uci(pv_line[0][p], b.chess960);
        }

        int score_display = best_score;
        string score_str;
        if (abs(score_display) >= MATE_IN_MAX) {
            int mate_dist = (best_score > 0 ? (MATE - best_score + 1) / 2 : -(MATE + best_score) / 2);
            score_str = "mate " + to_string(mate_dist);
        } else {
            score_str = "cp " + to_string(score_display);
        }

        cout << "info depth " << depth << " score " << score_str
             << " nodes " << nodes_searched
             << " nps " << nps
             << " time " << tm.elapsed()
             << " pv" << pv_str << endl;

        // Time management check
        if (!tm.infinite && !tm.depth_limited) {
            bool best_changed = (previous_best != best_move);
            if (best_changed) stable_iterations = 0;
            else stable_iterations++;
            int eval_drop = 0;
            tm.adjust_for_stability(best_changed, eval_drop);
            if (tm.time_passed_soft() && depth >= 6) break;
        }
        previous_best = best_move;

        if (depth == max_depth && tm.depth_limited) break;
    }

    cout << "bestmove " << move_to_uci(best_root_move, b.chess960) << endl;
    searching.store(false);
}

// ============================================================
//  UCI INTERFACE
// ============================================================

struct UciOption {
    string name, type, def_val;
    int min_val, max_val;
};

vector<UciOption> options;

void init_options() {
    options = {
        {"Hash", "spin", "16", 1, 2048},
        {"Move Overhead", "spin", "10", 0, 5000},
        {"UCI_Chess960", "check", "false", 0, 0},
        {"Ponder", "check", "false", 0, 0}
    };
}

int main() {
    // Initialization
    init_bitboards();
    init_zobrist();
    init_magics(BISHOP, bishop_magics, (U64(*)[512])bishop_attacks, BISHOP_MAGICS);
    init_magics(ROOK, rook_magics, (U64(*)[512])rook_attacks, ROOK_MAGICS);
    init_lmr();
    TT.resize(hash_mb);
    init_options();

    cout << "Aegis 2.0 UCI Chess Engine" << endl;

    Board board;
    board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    board.chess960 = false;

    string line;
    while (getline(cin, line)) {
        istringstream iss(line);
        string cmd;
        iss >> skipws >> cmd;

        if (cmd == "uci") {
            cout << "id name Aegis 2.0" << endl;
            cout << "id author Aegis Team" << endl;
            for (auto& o : options) {
                cout << "option name " << o.name << " type " << o.type;
                if (o.type == "spin") cout << " default " << o.def_val << " min " << o.min_val << " max " << o.max_val;
                else if (o.type == "check") cout << " default " << o.def_val;
                cout << endl;
            }
            cout << "uciok" << endl;
        }
        else if (cmd == "isready") {
            cout << "readyok" << endl;
        }
        else if (cmd == "setoption") {
            string name_tok, name;
            iss >> name_tok;
            while (true) {
                string s; iss >> s;
                if (s == "value") break;
                if (!name.empty()) name += " ";
                name += s;
            }
            string value;
            iss >> value;
            for (auto& o : options) {
                if (o.name == name) {
                    o.def_val = value;
                    if (name == "Hash") { hash_mb = stoi(value); TT.resize(hash_mb); }
                    else if (name == "Move Overhead") { move_overhead = stoi(value); }
                    else if (name == "UCI_Chess960") { uci_chess960 = (value == "true"); board.chess960 = uci_chess960; }
                    else if (name == "Ponder") { ponder_enabled = (value == "true"); }
                    break;
                }
            }
        }
        else if (cmd == "ucinewgame") {
            TT.clear();
            sd.clear();
        }
        else if (cmd == "position") {
            string pos_type;
            iss >> pos_type;
            if (pos_type == "startpos") {
                board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
                board.chess960 = uci_chess960;
            } else if (pos_type == "fen") {
                string fen;
                // Collect up to 6 FEN tokens (or until "moves")
                vector<string> fen_tokens;
                string tok;
                while (iss >> tok) {
                    if (tok == "moves") break;
                    fen_tokens.push_back(tok);
                }
                string fen_str;
                for (auto& t : fen_tokens) { if (!fen_str.empty()) fen_str += " "; fen_str += t; }
                board.set_fen(fen_str);
                board.chess960 = uci_chess960;
                // If we saw "moves", parse moves now
                if (tok == "moves") {
                    string mv;
                    while (iss >> mv) {
                        Move m = move_from_uci(mv, board.chess960, board);
                        StateInfo si;
                        board.do_move(m, si);
                    }
                }
                continue;
            }
            // Parse moves
            string mv_tok;
            iss >> mv_tok;
            if (mv_tok == "moves") {
                string mv;
                while (iss >> mv) {
                    Move m = move_from_uci(mv, board.chess960, board);
                    StateInfo si;
                    board.do_move(m, si);
                }
            }
        }
        else if (cmd == "go") {
            tm.infinite = false;
            tm.depth_limited = false;
            tm.max_depth = MAX_PLY;
            I64 wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;
            int max_depth = MAX_PLY;
            int max_nodes = 0;
            bool perft_mode = false;
            int perft_depth = 0;
            vector<Move> search_moves;
            string param;
            while (iss >> param) {
                if (param == "infinite") tm.infinite = true;
                else if (param == "wtime") iss >> wtime;
                else if (param == "btime") iss >> btime;
                else if (param == "winc") iss >> winc;
                else if (param == "binc") iss >> binc;
                else if (param == "movestogo") iss >> movestogo;
                else if (param == "depth") { iss >> max_depth; tm.depth_limited = true; }
                else if (param == "nodes") iss >> max_nodes;
                else if (param == "perft") { iss >> perft_depth; perft_mode = true; }
                else if (param == "movetime") {
                    I64 mt; iss >> mt;
                    wtime = btime = mt;
                    winc = binc = 0;
                    movestogo = 1;
                    tm.timeman_active = true;
                    tm.infinite = false;
                }
            }
            if (perft_mode) {
                perft_nodes = 0;
                if (perft_depth > 0)
                    perft_divide(board, perft_depth);
                else
                    cout << "Nodes searched: 0" << endl;
                continue;
            }
            tm.start = chrono::steady_clock::now();
            if (tm.infinite || (wtime == 0 && btime == 0 && !tm.depth_limited)) {
                tm.infinite = true;
                tm.soft_limit = 1LL << 62;
                tm.hard_limit = 1LL << 62;
            } else {
                tm.init(wtime, btime, winc, binc, movestogo, board.side_to_move, move_overhead);
            }
            tm.max_depth = max_depth;
            if (search_thread.joinable()) search_thread.join();
            search_thread = thread([board_copy = board, max_depth, search_moves]() {
                start_search(board_copy, max_depth, search_moves);
            });
        }
        else if (cmd == "stop") {
            stop_flag.store(true);
            if (search_thread.joinable()) search_thread.join();
        }
        else if (cmd == "ponderhit") {
            tm.infinite = false;
        }
        else if (cmd == "quit") {
            stop_flag.store(true);
            if (search_thread.joinable()) search_thread.join();
            break;
        }
        else if (cmd == "d") {
            // Draw board
            for (int r = 7; r >= 0; --r) {
                cout << r + 1 << " ";
                for (int f = 0; f < 8; ++f) {
                    Square s = make_square(f, r);
                    PieceType pt = board.piece_on(s);
                    char c;
                    if (pt == NO_PIECE_TYPE) c = '.';
                    else {
                        switch (pt) {
                            case PAWN: c = 'p'; break;
                            case KNIGHT: c = 'n'; break;
                            case BISHOP: c = 'b'; break;
                            case ROOK: c = 'r'; break;
                            case QUEEN: c = 'q'; break;
                            case KING: c = 'k'; break;
                            default: c = '?';
                        }
                        if (board.color_on(s) == WHITE) c = toupper(c);
                    }
                    cout << c << " ";
                }
                cout << endl;
            }
            cout << "  a b c d e f g h\n";
            cout << "FEN: " << board.fen(board.chess960) << endl;
            cout << "Key: " << hex << board.state.zobrist << dec << endl;
        }
        else if (cmd == "eval") {
            int s = evaluate(board);
            cout << "Static evaluation: " << s << " cp (from " << (board.side_to_move == WHITE ? "white" : "black") << " to move)\n";
        }
        else if (cmd == "perft") {
            int depth;
            iss >> depth;
            if (depth <= 0) depth = 5;
            auto t1 = chrono::steady_clock::now();
            perft_nodes = 0;
            if (depth <= 6) {
                perft_divide(board, depth);
            } else {
                perft(board, depth);
                cout << "Nodes searched: " << perft_nodes << endl;
            }
            auto t2 = chrono::steady_clock::now();
            auto ms = chrono::duration_cast<chrono::milliseconds>(t2 - t1).count();
            cout << "Time: " << ms << " ms, NPS: " << (perft_nodes / max<I64>(1, ms) * 1000) << endl;
        }
        else {
            // Unknown command, ignore
        }
    }
    return 0;
}
