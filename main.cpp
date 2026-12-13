// Aegis 3.0 | Aegis Project | C++17
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace aegis {
using U64 = std::uint64_t;
using Move = std::uint16_t;
using Clock = std::chrono::steady_clock;
using Millis = std::int64_t;
constexpr int MAX_PLY = 128, MAX_MOVES = 256, INF = 32000, MATE = 31000, MATE_BOUND = MATE - MAX_PLY;
constexpr auto relaxed = std::memory_order_relaxed;
enum Color { WHITE, BLACK };
enum Kind { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, EMPTY = 12 };
enum Flag { NORMAL = 0, EP = 5, CASTLE = 6 };
constexpr char names[] = "PNBRQKpnbrqk.";
constexpr char startFen[] = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr int phaseValue[6] = {0,1,1,2,4,0};
constexpr int price[6] = {100,320,330,500,950,20000};
constexpr int piece(int c, int t) { return 6*c+t; }
constexpr int fileOf(int s) { return s&7; }
constexpr int rankOf(int s) { return s>>3; }
constexpr int pushDir(int c) { return c ? -8 : 8; }
constexpr int relativeRank(int c, int s) { return rankOf(s) ^ (7*c); }
constexpr U64 bit(int s) { return U64(1)<<s; }
constexpr U64 fileMask(int f) { return 0x0101010101010101ULL<<f; }
constexpr U64 rankMask(int r) { return 0xffULL<<(r*8); }
constexpr U64 home(int c) { return rankMask(7*c); }
constexpr bool inside(int x, int y) { return unsigned(x)<8 && unsigned(y)<8; }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int pop(U64& b) { int s=lsb(b); b&=b-1; return s; }
inline bool multiple(U64 b) { return (b&(b-1))!=0; }
inline int manhattan(int a, int b) { return std::abs(rankOf(a)-rankOf(b))+std::abs(fileOf(a)-fileOf(b)); }
constexpr Move encode(int a, int b, int f=NORMAL) { return Move(a|(b<<6)|(f<<12)); }
constexpr int from(Move m) { return m&63; }
constexpr int to(Move m) { return (m>>6)&63; }
constexpr int flag(Move m) { return m>>12; }
constexpr bool promotes(Move m) { return flag(m)>=KNIGHT && flag(m)<=QUEEN; }
constexpr int kingDest(int a,int b) { return (a&56)+(a<b ? 6 : 2); }
constexpr int rookDest(int a,int b) { return (a&56)+(a<b ? 5 : 3); }
std::string squareName(int s) { return std::string{char('a'+fileOf(s)),char('1'+rankOf(s))}; }
int readSquare(const std::string& s) {
    if(s.size()!=2 || !inside(s[0]-'a',s[1]-'1')) return -1;
    return (s[1]-'1')*8+s[0]-'a';
}
std::string uciMove(Move m, bool frc) {
    if(!m) return "0000";
    int dst=flag(m)==CASTLE && !frc ? kingDest(from(m),to(m)) : to(m);
    std::string text=squareName(from(m))+squareName(dst);
    if(promotes(m)) text+=names[6+flag(m)];
    return text;
}
Millis nowMs() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }
std::mutex outputMutex;
void send(const std::string& text) {
    std::lock_guard<std::mutex> guard(outputMutex);
    std::cout<<text<<'\n'<<std::flush;
}
U64 random64(U64& x) {
    U64 z=(x+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}

// Multipliers are checked over every relevant occupancy before use.
constexpr U64 rookSeed[64]={
    0x8a80104000800020ULL,0x140002000100040ULL,0x2801880a0017001ULL,0x100081001000420ULL,
    0x200020010080420ULL,0x3001c0002010008ULL,0x8480008002000100ULL,0x2080088004402900ULL,
    0x800098204000ULL,0x2024401000200040ULL,0x100802000801000ULL,0x120800800801000ULL,
    0x208808088000400ULL,0x2802200800400ULL,0x2200800100020080ULL,0x801000060821100ULL,
    0x80044006422000ULL,0x100808020004000ULL,0x12108a0010204200ULL,0x140848010000802ULL,
    0x481828014002800ULL,0x8094004002004100ULL,0x4010040010010802ULL,0x20008806104ULL,
    0x100400080208000ULL,0x2040002120081000ULL,0x21200680100081ULL,0x20100080080080ULL,
    0x2000a00200410ULL,0x20080800400ULL,0x80088400100102ULL,0x80004600042881ULL,
    0x4040008040800020ULL,0x440003000200801ULL,0x4200011004500ULL,0x188020010100100ULL,
    0x14800401802800ULL,0x2080040080800200ULL,0x124080204001001ULL,0x200046502000484ULL,
    0x480400080088020ULL,0x1000422010034000ULL,0x30200100110040ULL,0x100021010009ULL,
    0x2002080100110004ULL,0x202008004008002ULL,0x20020004010100ULL,0x2048440040820001ULL,
    0x101002200408200ULL,0x40802000401080ULL,0x4008142004410100ULL,0x2060820c0120200ULL,
    0x1001004080100ULL,0x20c020080040080ULL,0x2935610830022400ULL,0x44440041009200ULL,
    0x280001040802101ULL,0x2100190040002085ULL,0x80c0084100102001ULL,0x4024081001000421ULL,
    0x20030a0244872ULL,0x12001008414402ULL,0x2006104900a0804ULL,0x1004081002402ULL
};
constexpr U64 bishopSeed[64]={
    0x40040844404084ULL,0x2004208a004208ULL,0x10190041080202ULL,0x108060845042010ULL,
    0x581104180800210ULL,0x2112080446200010ULL,0x1080820820060210ULL,0x3c0808410220200ULL,
    0x4050404440404ULL,0x21001420088ULL,0x24d0080801082102ULL,0x1020a0a020400ULL,
    0x40308200402ULL,0x4011002100800ULL,0x401484104104005ULL,0x801010402020200ULL,
    0x400210c3880100ULL,0x404022024108200ULL,0x810018200204102ULL,0x4002801a02003ULL,
    0x85040820080400ULL,0x810102c808880400ULL,0xe900410884800ULL,0x8002020480840102ULL,
    0x220200865090201ULL,0x2010100a02021202ULL,0x152048408022401ULL,0x20080002081110ULL,
    0x4001001021004000ULL,0x800040400a011002ULL,0xe4004081011002ULL,0x1c004001012080ULL,
    0x8004200962a00220ULL,0x8422100208500202ULL,0x2000402200300c08ULL,0x8646020080080080ULL,
    0x80020a0200100808ULL,0x2010004880111000ULL,0x623000a080011400ULL,0x42008c0340209202ULL,
    0x209188240001000ULL,0x400408a884001800ULL,0x110400a6080400ULL,0x1840060a44020800ULL,
    0x90080104000041ULL,0x201011000808101ULL,0x1a2208080504f080ULL,0x8012020600211212ULL,
    0x500861011240000ULL,0x180806108200800ULL,0x4000020e01040044ULL,0x300000261044000aULL,
    0x802241102020002ULL,0x20906061210001ULL,0x5a84841004010310ULL,0x4010801011c04ULL,
    0xa010109502200ULL,0x4a02012000ULL,0x500201010098b028ULL,0x8040002811040900ULL,
    0x28000010020204ULL,0x6000020202d0240ULL,0x8918844842082200ULL,0x4010011029020020ULL
};
constexpr int dx[8]={1,0,-1,0,1,1,-1,-1}, dy[8]={0,1,0,-1,1,-1,1,-1};
U64 rays(int s, bool diagonal, U64 occupied, bool inner) {
    U64 attacks=0;
    for(int d=4*int(diagonal);d<4*int(diagonal)+4;++d) {
        int x=fileOf(s)+dx[d], y=rankOf(s)+dy[d];
        while(inside(x,y)) {
            if(inner && !inside(x+dx[d],y+dy[d])) break;
            U64 b=bit(8*y+x);
            attacks|=b;
            if(occupied&b) break;
            x+=dx[d]; y+=dy[d];
        }
    }
    return attacks;
}
struct Magic {
    U64 mask, factor, *table;
    int shift;
    U64 operator()(U64 occupied) const {
        U64 subset=occupied&mask;
        if(factor) return table[(subset*factor)>>shift];
        unsigned pos=0, i=0;
        for(U64 b=mask;b;b&=b-1) pos|=unsigned((subset>>lsb(b))&1)<<i++;
        return table[pos];
    }
    int init(int s, bool diagonal, U64* base) {
        mask=rays(s,diagonal,0,true); table=base;
        int n=1<<popcount(mask);
        shift=64-popcount(mask);
        U64 occ[4096], attacks[4096], subset=0, seed=0xfefecafe1234ULL+s;
        for(int i=0;i<n;++i) {
            occ[i]=subset; attacks[i]=rays(s,diagonal,subset,false);
            subset=(subset-mask)&mask;
        }
        for(int trial=0;trial<1024;++trial) {
            U64 magic=diagonal ? bishopSeed[s] : rookSeed[s];
            if(trial) {
                magic=random64(seed); magic&=random64(seed); magic&=random64(seed);
                if (__builtin_popcountll((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            }
            std::fill_n(table,n,U64(0));
            int i=0;
            for(;i<n;++i) {
                U64& a=table[(occ[i]*magic)>>shift];
                if(a && a!=attacks[i]) break;
                a=attacks[i];
            }
            if(i==n) { factor=magic; return n; }
        }
        // Dense subset indexing is a bounded fallback for edited multipliers.
        factor=0; std::copy_n(attacks,n,table);
        return n;
    }
};
alignas(64) U64 attackTable[102400+5248];
Magic rook[64], bishop[64];
U64 pawnAtt[2][64], knightAtt[64], kingAtt[64], between[64][64], along[64][64];
U64 adjacent[8], ahead[2][8], zPiece[12][64], zSide, zRights[2][8], zEp[64];
int LMR[MAX_PLY+1][MAX_MOVES+1];
double magicMs;
void initialize() {
    auto begin=Clock::now();
    int offset=0;
    for(int s=0;s<64;++s) {
        offset+=rook[s].init(s,false,attackTable+offset);
        offset+=bishop[s].init(s,true,attackTable+offset);
    }
    magicMs=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    U64 seed=0xae916150310cc321ULL;
    zSide=random64(seed);
    for(auto& a:zPiece) for(U64& k:a) k=random64(seed);
    for(auto& a:zRights) for(U64& k:a) k=random64(seed);
    for(U64& k:zEp) k=random64(seed);
    for(int f=0;f<8;++f) {
        if(f>0) adjacent[f]|=fileMask(f-1);
        if(f<7) adjacent[f]|=fileMask(f+1);
        for(int r=0;r<8;++r) if(r!=f) ahead[int(r<f)][f]|=rankMask(r);
    }
    for(int s=0;s<64;++s) {
        int x=fileOf(s),y=rankOf(s);
        for(int t=0;t<64;++t) {
            int a=std::abs(x-fileOf(t)), b=rankOf(t)-y;
            if(a*std::abs(b)==2) knightAtt[s]|=bit(t);
            if(std::max(a,std::abs(b))==1) kingAtt[s]|=bit(t);
            if(a==1 && std::abs(b)==1) pawnAtt[int(b<0)][s]|=bit(t);
        }
        for(int d=0;d<8;++d) {
            U64 path=0;
            for(int i=x+dx[d],j=y+dy[d];inside(i,j);i+=dx[d],j+=dy[d]) {
                between[s][j*8+i]=path; path|=bit(j*8+i);
            }
            for(U64 b=path;b;) along[s][pop(b)]=path;
        }
    }
    for(int d=1;d<=MAX_PLY;++d) for(int m=1;m<=MAX_MOVES;++m)
        LMR[d][m]=int(0.65+std::log(double(d))*std::log(double(m))/2.25);
}

enum Term {
    MOB_N,MOB_B,MOB_R,MOB_Q,BISHOP_PAIR,ROOK_OPEN,ROOK_SEMI,ROOK_SEVENTH,OUTPOST,
    DOUBLED,ISOLATED,BACKWARD,PASS0,PASS1,PASS2,PASS3,PASS4,PASS5,PASS6,PASS7,
    PROTECTED,CONNECTED,OWN_DISTANCE,THEIR_DISTANCE,SHIELD2,SHIELD3,KING_OPEN,KING_SEMI,
    DANGER,MOP_EDGE,MOP_NEAR,TEMPO,TERM_COUNT
};
constexpr int TERMS=6+6*64, FEATURES=TERMS+TERM_COUNT;
struct PhaseWeights {
    int material[6], pst[6][64], term[TERM_COUNT];
    int& weight(int i) {
        if(i<6) return material[i];
        if(i<TERMS) return pst[(i-6)/64][(i-6)%64];
        return term[i-TERMS];
    }
};
struct EvalParams { PhaseWeights mg,eg; };
// PeSTO material and PSTs (Ronald Friederich), a8 through h1. Terms follow enum Term.
EvalParams params = {
    {
        {82,337,365,477,1025,0},
        {
            {
                  0,  0,  0,  0,  0,  0,  0,  0,
                 98,134, 61, 95, 68,126, 34,-11,
                 -6,  7, 26, 31, 65, 56, 25,-20,
                -14, 13,  6, 21, 23, 12, 17,-23,
                -27, -2, -5, 12, 17,  6, 10,-25,
                -26, -4, -4,-10,  3,  3, 33,-12,
                -35, -1,-20,-23,-15, 24, 38,-22,
                  0,  0,  0,  0,  0,  0,  0,  0
            },{
               -167,-89,-34,-49, 61,-97,-15,-107,
                -73,-41, 72, 36, 23, 62,  7, -17,
                -47, 60, 37, 65, 84,129, 73,  44,
                 -9, 17, 19, 53, 37, 69, 18,  22,
                -13,  4, 16, 13, 28, 19, 21,  -8,
                -23, -9, 12, 10, 19, 17, 25, -16,
                -29,-53,-12, -3, -1, 18,-14, -19,
               -105,-21,-58,-33,-17,-28,-19, -23
            },{
                -29,  4,-82,-37,-25,-42,  7, -8,
                -26, 16,-18,-13, 30, 59, 18,-47,
                -16, 37, 43, 40, 35, 50, 37, -2,
                 -4,  5, 19, 50, 37, 37,  7, -2,
                 -6, 13, 13, 26, 34, 12, 10,  4,
                  0, 15, 15, 15, 14, 27, 18, 10,
                  4, 15, 16,  0,  7, 21, 33,  1,
                -33, -3,-14,-21,-13,-12,-39,-21
            },{
                 32, 42, 32, 51, 63,  9, 31, 43,
                 27, 32, 58, 62, 80, 67, 26, 44,
                 -5, 19, 26, 36, 17, 45, 61, 16,
                -24,-11,  7, 26, 24, 35, -8,-20,
                -36,-26,-12, -1,  9, -7,  6,-23,
                -45,-25,-16,-17,  3,  0, -5,-33,
                -44,-16,-20, -9, -1, 11, -6,-71,
                -19,-13,  1, 17, 16,  7,-37,-26
            },{
                -28,  0, 29, 12, 59, 44, 43, 45,
                -24,-39, -5,  1,-16, 57, 28, 54,
                -13,-17,  7,  8, 29, 56, 47, 57,
                -27,-27,-16,-16, -1, 17, -2,  1,
                 -9,-26, -9,-10, -2, -4,  3, -3,
                -14,  2,-11, -2, -5,  2, 14,  5,
                -35, -8, 11,  2,  8, 15, -3,  1,
                 -1,-18, -9, 10,-15,-25,-31,-50
            },{
                -65, 23, 16,-15,-56,-34,  2, 13,
                 29, -1,-20, -7, -8, -4,-38,-29,
                 -9, 24,  2,-16,-20,  6, 22,-22,
                -17,-20,-12,-27,-30,-25,-14,-36,
                -49, -1,-27,-39,-46,-44,-33,-51,
                -14,-14,-22,-46,-44,-30,-15,-27,
                  1,  7, -8,-64,-43,-16,  9,  8,
                -15, 36, 12,-54,  8,-28, 24, 14
            }
        },
        {4,4,2,1,30,20,10,15,21, -11,-12,-9, 0,0,5,12,22,36,62,0,
         10,8,-1,1, 14,7,-16,-10, 2,0,0,15}
    },{
        {94,281,297,512,936,0},
        {
            {
                  0,  0,  0,  0,  0,  0,  0,  0,
                178,173,158,134,147,132,165,187,
                 94,100, 85, 67, 56, 53, 82, 84,
                 32, 24, 13,  5, -2,  4, 17, 17,
                 13,  9, -3, -7, -7, -8,  3, -1,
                  4,  7, -6,  1,  0, -5, -1, -8,
                 13,  8,  8, 10, 13,  0,  2, -7,
                  0,  0,  0,  0,  0,  0,  0,  0
            },{
                -58,-38,-13,-28,-31,-27,-63,-99,
                -25, -8,-25, -2, -9,-25,-24,-52,
                -24,-20, 10,  9, -1, -9,-19,-41,
                -17,  3, 22, 22, 22, 11,  8,-18,
                -18, -6, 16, 25, 16, 17,  4,-18,
                -23, -3, -1, 15, 10, -3,-20,-22,
                -42,-20,-10, -5, -2,-20,-23,-44,
                -29,-51,-23,-15,-22,-18,-50,-64
            },{
                -14,-21,-11, -8, -7, -9,-17,-24,
                 -8, -4,  7,-12, -3,-13, -4,-14,
                  2, -8,  0, -1, -2,  6,  0,  4,
                 -3,  9, 12,  9, 14, 10,  3,  2,
                 -6,  3, 13, 19,  7, 10, -3, -9,
                -12, -3,  8, 10, 13,  3, -7,-15,
                -14,-18, -7, -1,  4, -9,-15,-27,
                -23, -9,-23, -5, -9,-16, -5,-17
            },{
                 13, 10, 18, 15, 12, 12,  8,  5,
                 11, 13, 13, 11, -3,  3,  8,  3,
                  7,  7,  7,  5,  4, -3, -5, -3,
                  4,  3, 13,  1,  2,  1, -1,  2,
                  3,  5,  8,  4, -5, -6, -8,-11,
                 -4,  0, -5, -1, -7,-12, -8,-16,
                 -6, -6,  0,  2, -9, -9,-11, -3,
                 -9,  2,  3, -1, -5,-13,  4,-20
            },{
                 -9, 22, 22, 27, 27, 19, 10, 20,
                -17, 20, 32, 41, 58, 25, 30,  0,
                -20,  6,  9, 49, 47, 35, 19,  9,
                  3, 22, 24, 45, 57, 40, 57, 36,
                -18, 28, 19, 47, 31, 34, 39, 23,
                -16,-27, 15,  6,  9, 17, 10,  5,
                -22,-23,-30,-16,-16,-23,-36,-32,
                -33,-28,-22,-43, -5,-32,-20,-41
            },{
                -74,-35,-18,-18,-11, 15,  4,-17,
                -12, 17, 14, 17, 17, 38, 23, 11,
                 10, 17, 23, 15, 20, 45, 44, 13,
                 -8, 22, 24, 27, 26, 33, 26,  3,
                -18, -4, 21, 24, 27, 23,  9,-11,
                -19, -3, 11, 21, 23, 16,  7, -9,
                -27,-11,  4, 13, 14,  4, -5,-17,
                -53,-34,-21,-11,-28,-14,-24,-43
            }
        },
        {4,5,4,2,50,14,8,28,12, -17,-15,-10, 0,5,10,20,37,62,100,0,
         20,17,-6,6, 2,1,-3,-2, 0,9,7,8}
    }
};
struct BaseScore { int mg,eg; } baseScore[12][64];
void refreshWeights() {
    for(int i=0;i<12;++i) for(int s=0;s<64;++s) {
        int t=i%6, sign=i<6 ? 1 : -1, sq=i<6 ? s^56 : s;
        baseScore[i][s]={sign*(params.mg.material[t]+params.mg.pst[t][sq]),
                         sign*(params.eg.material[t]+params.eg.pst[t][sq])};
    }
}

struct Moves {
    Move list[MAX_MOVES];
    int n=0;
    void add(Move m) { if(n<MAX_MOVES) list[n++]=m; }
    void pawn(int a,int b,bool promotion) {
        if(!promotion) { add(encode(a,b)); return; }
        add(encode(a,b,QUEEN)); add(encode(a,b,KNIGHT));
        add(encode(a,b,ROOK)); add(encode(a,b,BISHOP));
    }
};
struct State {
    U64 key=0,pawnKey=0,rights=0;
    int ep=-1,half=0,full=1,mg=0,eg=0,phase=0;
};
struct Undo { State previous; int captured; };
struct Position {
    U64 bb[12]{}, sideBB[2]{};
    std::array<unsigned char,64> board;
    int stm=WHITE;
    State st;
    Position() { board.fill(EMPTY); }
    U64 all() const { return sideBB[0]|sideBB[1]; }
    U64 pieces(int c,int t) const { return bb[piece(c,t)]; }
    int king(int c) const { return lsb(pieces(c,KING)); }
    U64 sliders(int c,bool diagonal) const { return pieces(c,diagonal ? BISHOP : ROOK)|pieces(c,QUEEN); }
    U64 attackers(int s,int c,U64 occ) const {
        return occ & ((pawnAtt[c^1][s]&pieces(c,PAWN)) | (knightAtt[s]&pieces(c,KNIGHT)) |
            (kingAtt[s]&pieces(c,KING)) | (rook[s](occ)&sliders(c,false)) | (bishop[s](occ)&sliders(c,true)));
    }
    U64 checkers() const { return attackers(king(stm),stm^1,all()); }
    U64 attacks(int t,int s,U64 occ) const {
        if(t==KNIGHT) return knightAtt[s];
        if(t==BISHOP) return bishop[s](occ);
        if(t==ROOK) return rook[s](occ);
        return rook[s](occ)|bishop[s](occ);
    }
    bool capture(Move m) const { return flag(m)==EP || (flag(m)!=CASTLE && board[to(m)]!=EMPTY); }
    bool quiet(Move m) const { return !promotes(m) && !capture(m); }
    int victim(Move m) const { return flag(m)==EP ? int(PAWN) : board[to(m)]%6; }
    U64 epSources() const {
        if(st.ep<0) return 0;
        U64 sources=pawnAtt[stm^1][st.ep]&pieces(stm,PAWN), legal=0;
        U64 occ=(all()^bit(st.ep^8))|bit(st.ep);
        while(sources) {
            int s=pop(sources);
            if(!attackers(king(stm),stm^1,occ^bit(s))) legal|=bit(s);
        }
        return legal;
    }
    // A FEN target changes repetition identity only if en passant is legal.
    U64 epHash() const { return st.ep>=0 && epSources() ? zEp[st.ep] : 0; }
    template<bool Update=true> void change(int id,int s,int sign) {
        bb[id]^=bit(s); sideBB[id/6]^=bit(s);
        board[s]=static_cast<unsigned char>(sign>0 ? id : int(EMPTY));
        if constexpr(Update) {
            st.key^=zPiece[id][s];
            if(id%6==PAWN) st.pawnKey^=zPiece[id][s];
            st.phase+=sign*phaseValue[id%6];
            st.mg+=sign*baseScore[id][s].mg; st.eg+=sign*baseScore[id][s].eg;
        }
    }
    void makeMove(Move m, Undo& u) {
        int a=from(m), b=to(m), id=board[a], cap=flag(m)==EP ? b^8 : b;
        u.previous=st; u.captured=flag(m)==CASTLE ? int(EMPTY) : int(board[cap]);
        st.key^=zSide^epHash(); st.ep=-1; st.full+=stm;
        st.half=(id%6==PAWN || u.captured!=EMPTY) ? 0 : st.half+1;
        if(st.rights) {
            U64 lost=st.rights&(bit(a)|bit(b)|(id%6==KING ? home(stm) : U64(0)));
            st.rights^=lost;
            while(lost) { int s=pop(lost); st.key^=zRights[s>>5][fileOf(s)]; }
        }
        change(id,a,-1);
        if(flag(m)==CASTLE) {
            change(piece(stm,ROOK),b,-1);
            change(id,kingDest(a,b),1); change(piece(stm,ROOK),rookDest(a,b),1);
        } else {
            if(u.captured!=EMPTY) change(u.captured,cap,-1);
            change(promotes(m) ? piece(stm,flag(m)) : id,b,1);
            if(id%6==PAWN && std::abs(b-a)==16) st.ep=(a+b)/2;
        }
        stm^=1;
        if(st.ep>=0) st.key^=epHash();
    }
    void unmakeMove(Move m,const Undo& u) {
        int a=from(m), b=to(m);
        stm^=1;
        if(flag(m)==CASTLE) {
            change<false>(piece(stm,KING),kingDest(a,b),-1);
            change<false>(piece(stm,ROOK),rookDest(a,b),-1);
            change<false>(piece(stm,KING),a,1); change<false>(piece(stm,ROOK),b,1);
        } else {
            int id=board[b];
            change<false>(id,b,-1); change<false>(promotes(m) ? piece(stm,PAWN) : id,a,1);
            if(u.captured!=EMPTY) change<false>(u.captured,flag(m)==EP ? b^8 : b,1);
        }
        st=u.previous;
    }
    State makeNull() {
        State old=st;
        st.key^=epHash()^zSide; st.ep=-1; st.half=0; stm^=1;
        return old;
    }
    void unmakeNull(const State& old) { st=old; stm^=1; }
    bool canCastle(int k,int r) const {
        const int kd=kingDest(k,r),rd=rookDest(k,r);
        const U64 bare=all()^bit(k)^bit(r);
        if(bare&(between[k][kd]|between[r][rd]|bit(kd)|bit(rd))) return false;
        // Keep the rook for transit tests, then relocate both pieces simultaneously.
        for(U64 path=between[k][kd];path;) if(attackers(pop(path),stm^1,all()^bit(k))) return false;
        return !attackers(kd,stm^1,bare|bit(rd));
    }
    void generate(Moves& out,U64 checks,bool noisy=false) const {
        out.n=0;
        int c=stm, them=c^1, k=king(c);
        U64 us=sideBB[c], enemy=sideBB[them], occ=us|enemy;
        U64 targets=~(us|pieces(them,KING));
        noisy=noisy && !checks;
        if(!checks && !noisy) for(U64 r=st.rights&home(c);r;) {
            int s=pop(r);
            if(canCastle(k,s)) out.add(encode(k,s,CASTLE));
        }
        for(U64 b=kingAtt[k]&targets&(noisy ? enemy : ~U64(0));b;) {
            int s=pop(b);
            if(!attackers(s,them,occ^bit(k))) out.add(encode(k,s));
        }
        if(st.ep>=0) for(U64 b=epSources();b;) out.add(encode(pop(b),st.ep,EP));
        if(multiple(checks)) return;
        if(checks) targets&=checks|between[k][lsb(checks)];
        U64 raysToKing=(rook[k](enemy)&sliders(them,false))|(bishop[k](enemy)&sliders(them,true));
        U64 pinned=0;
        while(raysToKing) {
            U64 blockers=between[k][pop(raysToKing)]&us;
            if(!multiple(blockers)) pinned|=blockers;
        }
        for(U64 pawns=pieces(c,PAWN);pawns;) {
            int a=pop(pawns), b=a+pushDir(c), rank=relativeRank(c,a);
            U64 ok=(pinned&bit(a)) ? targets&along[k][a] : targets;
            if(board[b]==EMPTY && (!noisy || rank==6)) {
                if(ok&bit(b)) out.pawn(a,b,rank==6);
                if(rank==1 && board[b+pushDir(c)]==EMPTY && (ok&bit(b+pushDir(c)))) out.add(encode(a,b+pushDir(c)));
            }
            for(U64 dest=pawnAtt[c][a]&ok&enemy;dest;) out.pawn(a,pop(dest),rank==6);
        }
        if(noisy) targets&=enemy;
        for(int t=KNIGHT;t<=QUEEN;++t) for(U64 b=pieces(c,t);b;) {
            int s=pop(b);
            U64 dest=attacks(t,s,occ)&targets;
            if(pinned&bit(s)) dest&=along[k][s];
            while(dest) out.add(encode(s,pop(dest)));
        }
    }
    Move parseMove(const std::string& text,bool frc) const {
        Moves moves;
        generate(moves,checkers());
        for(int i=0;i<moves.n;++i) if(uciMove(moves.list[i],frc)==text) return moves.list[i];
        return 0;
    }
    bool insufficient() const {
        if(pieces(0,PAWN)|pieces(1,PAWN)|sliders(0,false)|sliders(1,false)) return false;
        U64 ns=pieces(0,KNIGHT)|pieces(1,KNIGHT), bs=pieces(0,BISHOP)|pieces(1,BISHOP);
        constexpr U64 dark=0xaa55aa55aa55aa55ULL;
        return !multiple(ns|bs) || (!ns && (!(bs&dark) || !(bs&~dark)));
    }
    bool load(const std::string& fen) {
        *this=Position();
        std::istringstream in(fen);
        std::string layout,color,rights,target;
        if(!(in>>layout>>color>>rights>>target) || (color!="w" && color!="b")) return false;
        stm=color=="b";
        int f=0,r=7;
        for(char ch:layout) {
            if(ch=='/') { if(f!=8 || !r) return false; --r; f=0; continue; }
            if(ch>='1' && ch<='8') { f+=ch-'0'; if(f>8) return false; continue; }
            int id=0;
            while(id<12 && names[id]!=ch) ++id;
            if(id==12 || !inside(f,r) || (id%6==PAWN && (r==0 || r==7))) return false;
            change(id,8*r+f,1); ++f;
        }
        if(r || f!=8) return false;
        for(int c=0;c<2;++c) if(popcount(pieces(c,KING))!=1 || popcount(sideBB[c])>16) return false;
        if(kingAtt[king(0)]&pieces(1,KING)) return false;
        if(stm) st.key^=zSide;
        bool used[2][2]{};
        if(rights!="-") for(char ch:rights) {
            int c=ch>='a' && ch<='z', k=king(c);
            char label=char(ch-(c ? 'a'-'A' : 0));
            if(!(bit(k)&home(c))) return false;
            int rf=-1;
            if(label=='K' || label=='Q') {
                int step=label=='K' ? -1 : 1;
                for(int x=step<0 ? 7 : 0;x!=fileOf(k);x+=step)
                    if(board[56*c+x]==piece(c,ROOK)) { rf=x; break; }
            } else if(label>='A' && label<='H') rf=label-'A';
            if(rf<0 || board[56*c+rf]!=piece(c,ROOK) || used[c][rf>fileOf(k)]) return false;
            used[c][rf>fileOf(k)]=true;
            st.rights|=bit(56*c+rf); st.key^=zRights[c][rf];
        }
        if(target!="-") {
            int s=readSquare(target);
            if(s<0 || relativeRank(stm,s)!=5 || board[s]!=EMPTY || board[s^8]!=piece(stm^1,PAWN)) return false;
            st.ep=s; st.key^=epHash();
        }
        long long half=0,full=1;
        if(in>>half) {
            st.half=int(std::clamp(half,0LL,1000000000LL));
            if(in>>full) st.full=int(std::clamp(full,1LL,1000000000LL));
        }
        return true;
    }
    std::string castling(bool frc) const {
        std::string text;
        for(int c=0;c<2;++c) for(int f=7;f>=0;--f) if(st.rights&bit(56*c+f)) {
            char ch=char('A'+f);
            if(!frc && fileOf(king(c))==4 && (f==0 || f==7)) ch=f ? 'K' : 'Q';
            text+=char(ch+(c ? 'a'-'A' : 0));
        }
        return text.empty() ? "-" : text;
    }
    std::string fen(bool frc) const {
        std::ostringstream out;
        for(int r=7;r>=0;--r) {
            int blank=0;
            for(int f=0;f<8;++f) {
                int id=board[8*r+f];
                if(id==EMPTY) { ++blank; continue; }
                if(blank) { out<<blank; blank=0; }
                out<<names[id];
            }
            if(blank) out<<blank;
            if(r) out<<'/';
        }
        out<<(stm ? " b " : " w ")<<castling(frc)<<' '<<(st.ep<0 ? "-" : squareName(st.ep))<<' '<<st.half<<' '<<st.full;
        return out.str();
    }
};

// Keep the target out of occ. Each removed attacker can reveal another slider.
int see(const Position& p,Move m) {
    if(flag(m)==CASTLE) return 0;
    const int a=from(m),b=to(m);
    int gain[64],d=0,occupant=promotes(m) ? flag(m) : p.board[a]%6;
    gain[0]=(p.capture(m) ? price[p.victim(m)] : 0)+(promotes(m) ? price[occupant]-price[PAWN] : 0);
    U64 occ=p.all()&~(bit(a)|bit(b));
    if(flag(m)==EP) occ&=~bit(b^8);
    for(int side=p.stm^1;occupant!=KING && d<63;side^=1) {
        U64 available=p.attackers(b,side,occ);
        if(!available) break;
        int source=-1,kind=PAWN;
        for(int t=PAWN;t<=KING && source<0;++t) {
            for(U64 candidates=available&p.pieces(side,t);candidates;) {
                int s=pop(candidates);
                U64 after=(occ^bit(s))|bit(b);
                int k=t==KING ? b : p.king(side);
                if(p.attackers(k,side^1,after)&~bit(b)) continue;
                source=s; kind=t; break;
            }
        }
        if(source<0) break;
        bool promote=kind==PAWN && relativeRank(side,b)==7;
        gain[d+1]=price[occupant]-gain[d]+(promote ? price[QUEEN]-price[PAWN] : 0);
        ++d; occupant=promote ? int(QUEEN) : kind; occ^=bit(source);
    }
    while(d) { gain[d-1]=std::min(gain[d-1],-gain[d]); --d; }
    return gain[0];
}

struct Trace {
    int count[FEATURES]{};
    int phase=0;
};
U64 pawnThreats(int c,U64 pawns) {
    U64 left=(pawns&~fileMask(0))>>1,right=(pawns&~fileMask(7))<<1;
    return c ? (left|right)>>8 : (left|right)<<8;
}
template<bool Record=false> int evaluate(const Position& p,Trace* trace=nullptr) {
    int mg=p.st.mg,eg=p.st.eg,phase=std::min(24,p.st.phase);
    if constexpr(Record) {
        *trace=Trace{}; trace->phase=phase;
        for(int id=0;id<12;++id) for(U64 pieces=p.bb[id];pieces;) {
            int s=pop(pieces),sign=id<6 ? 1 : -1;
            trace->count[id%6]+=sign;
            trace->count[6+64*(id%6)+(id<6 ? s^56 : s)]+=sign;
        }
    }
    U64 occ=p.all(),pawns[2]={p.pieces(0,PAWN),p.pieces(1,PAWN)};
    U64 threats[2]={pawnThreats(0,pawns[0]),pawnThreats(1,pawns[1])};
    for(int c=0;c<2;++c) {
        int them=c^1,k=p.king(c),enemyKing=p.king(them),sign=c ? -1 : 1;
        auto add=[&](int feature,int count=1) {
            int v=sign*count;
            mg+=v*params.mg.term[feature]; eg+=v*params.eg.term[feature];
            if constexpr(Record) trace->count[TERMS+feature]+=v;
        };
        U64 ours=pawns[c],theirs=pawns[them],passed=0;
        for(U64 b=ours;b;) {
            int s=pop(b),f=fileOf(s),r=rankOf(s),next=s+pushDir(c);
            U64 lane=fileMask(f),beside=adjacent[f],front=ahead[c][r];
            if(ours&lane&front) add(DOUBLED);
            else if(!(theirs&(lane|beside)&front)) passed|=bit(s);
            if(!(ours&beside)) add(ISOLATED);
            else if(!(ours&beside&~front) && ((threats[them]|theirs)&bit(next))) add(BACKWARD);
        }
        for(U64 b=passed;b;) {
            int s=pop(b);
            add(PASS0+relativeRank(c,s));
            if(threats[c]&bit(s)) add(PROTECTED);
            if(kingAtt[s]&adjacent[fileOf(s)]&passed) add(CONNECTED);
            add(OWN_DISTANCE,manhattan(k,s)); add(THEIR_DISTANCE,manhattan(enemyKing,s));
        }
        if(multiple(p.pieces(c,BISHOP))) add(BISHOP_PAIR);
        U64 safe=~(p.sideBB[c]|threats[them]);
        U64 zone=kingAtt[enemyKing]|bit(enemyKing);
        zone|=(them ? zone>>8 : zone<<8);
        int units=popcount(threats[c]&zone);
        constexpr int neutralMobility[4]={4,7,7,14};
        for(int t=KNIGHT;t<=QUEEN;++t) for(U64 b=p.pieces(c,t);b;) {
            int s=pop(b),f=fileOf(s),rr=relativeRank(c,s);
            U64 a=p.attacks(t,s,occ);
            add(MOB_N+t-KNIGHT,popcount(a&safe)-neutralMobility[t-KNIGHT]);
            if(a&zone) units+=1+std::min(3,popcount(a&zone))+(t==QUEEN);
            if(t==KNIGHT && rr>=3 && rr<=5 && (bit(s)&threats[c]) &&
               !(theirs&adjacent[f]&ahead[c][rankOf(s)])) add(OUTPOST);
            if(t==ROOK) {
                if(!(ours&fileMask(f))) add((theirs&fileMask(f)) ? ROOK_SEMI : ROOK_OPEN);
                if(rr==6) add(ROOK_SEVENTH);
            }
        }
        units=std::min(18,units);
        add(DANGER,units*units/2);
        for(int f=std::max(0,fileOf(k)-1);f<=std::min(7,fileOf(k)+1);++f) {
            U64 ownFile=ours&fileMask(f);
            if(!ownFile) add((theirs&fileMask(f)) ? KING_SEMI : KING_OPEN);
            if(relativeRank(c,k)<=1) {
                if(ownFile&rankMask(c ? 6 : 1)) add(SHIELD2);
                else if(ownFile&rankMask(c ? 5 : 2)) add(SHIELD3);
            }
        }
        if(!multiple(p.sideBB[them]) && !ours && (p.sliders(c,false) ||
           (p.pieces(c,BISHOP) && (multiple(p.pieces(c,BISHOP)) || p.pieces(c,KNIGHT))))) {
            add(MOP_EDGE,std::abs(2*fileOf(enemyKing)-7)+std::abs(2*rankOf(enemyKing)-7)-2);
            add(MOP_NEAR,14-manhattan(k,enemyKing));
        }
        if(c==p.stm) add(TEMPO);
    }
    int score=(mg*phase+eg*(24-phase))/24;
    return std::clamp(p.stm ? -score : score,-25000,25000);
}

enum Bound { BOUND_NONE, BOUND_UPPER, BOUND_LOWER, BOUND_EXACT };
struct Entry {
    Move move=0;
    int score=0,depth=-1,bound=BOUND_NONE;
};
int toTT(int score,int ply) {
    if(score>=MATE_BOUND) return score+ply;
    if(score<=-MATE_BOUND) return score-ply;
    return score;
}
int fromTT(int score,int ply) {
    if(score>=MATE_BOUND) return score-ply;
    if(score<=-MATE_BOUND) return score+ply;
    return score;
}
class TranspositionTable {
    struct Slot { std::atomic<U64> signature{0},data{0}; };
    struct alignas(64) Bucket { Slot slots[4]; };
    static_assert(sizeof(Bucket)==64,"TT bucket must be one cache line");
    std::unique_ptr<Bucket[]> table;
    std::size_t size=0;
    unsigned generation=0;
    std::size_t index(U64 key) const { return ((key>>32)*size)>>32; }
public:
    void resize(int mb) {
        std::size_t count=(std::size_t(mb)<<20)/sizeof(Bucket);
        if(size==count) return;
        auto next=std::make_unique<Bucket[]>(count);
        table=std::move(next); size=count; generation=0;
    }
    void clear() {
        for(std::size_t i=0;i<size;++i) for(Slot& s:table[i].slots) {
            s.data.store(0,relaxed); s.signature.store(0,relaxed);
        }
        generation=0;
    }
    void newSearch() { generation=(generation+1)&255U; }
    void prefetch(U64 key) const { __builtin_prefetch(&table[index(key)]); }
    Entry probe(U64 key,int ply) const {
        for(const Slot& s:table[index(key)].slots) {
            U64 sig=s.signature.load(std::memory_order_acquire),d=s.data.load(relaxed);
            if(d && (sig^d)==key)
                return {Move(d&65535),fromTT(int((d>>16)&65535)-32768,ply),int((d>>32)&255),int((d>>40)&3)};
        }
        return {};
    }
    void store(U64 key,Move m,int score,int depth,int bound,int ply) {
        Bucket& bucket=table[index(key)];
        Slot* selected=&bucket.slots[0];
        int worst=100000;
        for(Slot& s:bucket.slots) {
            U64 sig=s.signature.load(std::memory_order_acquire),d=s.data.load(relaxed);
            if(!d) { selected=&s; break; }
            int oldDepth=int((d>>32)&255),age=int((generation-unsigned(d>>42))&255U);
            if((sig^d)==key) {
                if(!age && oldDepth>depth+3 && bound!=BOUND_EXACT) return;
                if(!m) m=Move(d&65535);
                selected=&s; break;
            }
            int quality=oldDepth-8*age+4*int(((d>>40)&3)==BOUND_EXACT);
            if(quality<worst) { worst=quality; selected=&s; }
        }
        U64 d=U64(m)|(U64(toTT(score,ply)+32768)<<16)|(U64(depth)<<32)|(U64(bound)<<40)|(U64(generation)<<42);
        selected->data.store(d,relaxed);
        selected->signature.store(key^d,std::memory_order_release);
    }
    int hashfull() const {
        int used=0;
        for(int i=0;i<250;++i) for(const Slot& s:table[i].slots) {
            U64 d=s.data.load(relaxed);
            if(d && (d>>42)==generation) ++used;
        }
        return used;
    }
};
struct History {
    using Cell=std::int16_t;
    Cell history[2][64][64]{};
    Cell contHist[12][64][12][64]{};
    Cell corrHist[2][16384]{};
    Move killers[MAX_PLY][2]{},countermoves[64][64]{};
    static void reward(Cell& h,int bonus) { h+=bonus-h*std::abs(bonus)/1024; }
    int corrected(const Position& p,int raw) const { return raw+corrHist[p.stm][p.st.pawnKey&16383]/32; }
    void correct(const Position& p,int diff,int depth) {
        Cell& h=corrHist[p.stm][p.st.pawnKey&16383];
        int target=std::clamp(diff*32,-8192,8192);
        h+=(target-h)*std::min(32,depth+1)/128;
    }
};
struct Options { int hash=64,threads=1,overhead=50; bool frc=false; };
struct Signals {
    std::atomic<bool> stopped{false},pondering{false};
    std::atomic<Millis> hitTime{0};
    void ponderhit() {
        if(pondering.load()) { hitTime.store(nowMs()); pondering.store(false); }
    }
};
struct Limits {
    Millis time[2]={-1,-1},inc[2]{},movetime=-1;
    int movestogo=0,depth=MAX_PLY-2,mate=0;
    U64 nodes=0;
    bool infinite=false,restricted=false;
    std::vector<Move> searchmoves;
    bool allowed(Move m) const {
        return !restricted || std::find(searchmoves.begin(),searchmoves.end(),m)!=searchmoves.end();
    }
};
U64 nps(U64 nodes,double seconds) {
    return U64(std::min(1.8e19,double(nodes)/std::max(1e-9,seconds)));
}
struct Session {
    struct alignas(64) Count { std::atomic<U64> value{0}; } counts[64];
    const Options& options;
    const Limits& limits;
    Signals& signals;
    Clock::time_point start=Clock::now();
    Millis startMs=nowMs(),softLimit=0,hardLimit=0;
    bool adaptive=false;
    std::atomic<bool> finished{false};
    std::atomic<U64> tickets{0};
    Session(const Options& o,const Limits& l,Signals& s,int c):options(o),limits(l),signals(s) {
        if(l.infinite) return;
        if(l.movetime>=0) softLimit=hardLimit=std::max<Millis>(1,l.movetime-o.overhead);
        else if(l.time[c]>=0) {
            Millis usable=std::max<Millis>(1,l.time[c]-o.overhead);
            int mtg=l.movestogo>0 ? l.movestogo : 28;
            softLimit=std::clamp<Millis>(usable/mtg+l.inc[c]*4/5,1,usable);
            hardLimit=std::min(usable,4*softLimit); adaptive=true;
        }
    }
    bool halted() const { return signals.stopped.load(relaxed) || finished.load(relaxed); }
    Millis elapsed() const { return nowMs()-std::max(startMs,signals.hitTime.load(relaxed)); }
    bool visit(int id,U64 index) {
        if(halted()) return false;
        if(limits.nodes && tickets.fetch_add(1,relaxed)>=limits.nodes) { finished.store(true,relaxed); return false; }
        counts[id].value.store(index,relaxed);
        if(hardLimit && ((index&1023)==0 || index==1) && !signals.pondering.load() && elapsed()>=hardLimit) {
            finished.store(true,relaxed); return false;
        }
        return true;
    }
    U64 nodes() const {
        U64 n=0;
        for(int i=0;i<options.threads;++i) n+=counts[i].value.load(relaxed);
        return n;
    }
    bool timeToStop(int stable,bool volatilePV) const {
        if(!softLimit || signals.pondering.load()) return false;
        Millis budget=softLimit;
        if(adaptive) {
            if(volatilePV) budget=hardLimit;
            else if(stable>=4) budget=std::max<Millis>(1,softLimit*65/100);
        }
        return elapsed()>=budget;
    }
};

struct Ranked { Move move; int priority,gain; };
struct MovePicker {
    Ranked moves[MAX_MOVES];
    int n=0;
    Ranked next(int i) {
        int best=i;
        for(int j=i+1;j<n;++j) if(moves[j].priority>moves[best].priority) best=j;
        if(best!=i) std::swap(moves[i],moves[best]);
        return moves[i];
    }
};
struct Result { Move best=0,ponder=0; int score=0; };
class Searcher {
    struct Previous { Move m; int id; } stack[MAX_PLY+1]{};
    Move pvTable[MAX_PLY+1][MAX_PLY+1]{};
    int pvLength[MAX_PLY+1]{};
    U64 pathKeys[MAX_PLY+1]{};
    Position p;
    const std::vector<U64>& gameKeys;
    History& h;
    TranspositionTable& tt;
    Session& session;
    int id,selDepth=0,iteration=0;
    U64 localNodes=0;
    bool enter(int ply) {
        pvLength[ply]=0;
        pathKeys[ply]=p.st.key;
        selDepth=std::max(selDepth,ply);
        return session.visit(id,++localNodes);
    }
    void updatePV(int ply,Move m) {
        pvTable[ply][0]=m;
        std::copy_n(pvTable[ply+1],pvLength[ply+1],pvTable[ply]+1);
        pvLength[ply]=pvLength[ply+1]+1;
    }
    bool drawn(int ply) const {
        if(p.st.half>=100 || p.insufficient()) return true;
        int remaining=2,rootIndex=int(gameKeys.size())-1;
        int back=std::min(p.st.half,rootIndex+ply);
        for(int i=4;i<=back;i+=2) {
            int d=ply-i;
            U64 key=d>=0 ? pathKeys[d] : gameKeys[rootIndex+d];
            if(key==p.st.key && !--remaining) return true;
        }
        return false;
    }
    int terminal(int ply,U64 checks,bool draw) const {
        if(checks || !draw) {
            Moves moves; p.generate(moves,checks);
            if(!moves.n) return checks ? -MATE+ply : 0;
        }
        return draw ? 0 : h.corrected(p,evaluate(p));
    }
    // A free pawn push off the king's rays proves this is not stalemate.
    bool freePush() const {
        int k=p.king(p.stm);
        U64 b=p.pieces(p.stm,PAWN)&~(rook[k](0)|bishop[k](0));
        return ((p.stm ? b>>8 : b<<8)&~p.all())!=0;
    }
    Move counter(int ply) const {
        if(!ply || !stack[ply-1].m) return 0;
        Move m=stack[ply-1].m;
        return h.countermoves[from(m)][to(m)];
    }
    bool special(Move m,int ply) const {
        return m==h.killers[ply][0] || m==h.killers[ply][1] || m==counter(ply);
    }
    int historyValue(Move m,int ply) const {
        int value=h.history[p.stm][from(m)][to(m)],pc=p.board[from(m)];
        for(int i=1;i<=2 && ply>=i;++i) {
            Previous prev=stack[ply-i];
            if(!prev.m) break;
            value+=h.contHist[prev.id][to(prev.m)][pc][to(m)];
        }
        return value;
    }
    void train(Move m,int ply,int bonus) {
        History::reward(h.history[p.stm][from(m)][to(m)],bonus);
        int pc=p.board[from(m)];
        for(int i=1;i<=2 && ply>=i;++i) {
            Previous prev=stack[ply-i];
            if(!prev.m) break;
            History::reward(h.contHist[prev.id][to(prev.m)][pc][to(m)],bonus);
        }
    }
    void cutoff(Move m,int ply,int depth,const Move* quiets,int n) {
        if(h.killers[ply][0]!=m) { h.killers[ply][1]=h.killers[ply][0]; h.killers[ply][0]=m; }
        if(ply && stack[ply-1].m) {
            Move prev=stack[ply-1].m;
            h.countermoves[from(prev)][to(prev)]=m;
        }
        int bonus=std::min(512,16*depth*depth+16);
        train(m,ply,bonus);
        for(int i=0;i<n;++i) train(quiets[i],ply,-bonus);
    }
    void order(const Moves& list,MovePicker& picker,int ply,Move ttMove,bool noisy) const {
        constexpr int promotionRank[5]={0,3,1,2,4};
        Move reply=counter(ply);
        for(int i=0;i<list.n;++i) {
            Move m=list.list[i];
            if(!ply && !session.limits.allowed(m)) continue;
            bool capture=p.capture(m),promo=promotes(m);
            if(noisy && !capture && !promo) continue;
            int gain=capture ? see(p,m) : 0,score=0;
            if(m==ttMove) score=10000000;
            else if(capture && gain<0) score=-5000000+gain;
            else if(promo) score=4000000+promotionRank[flag(m)]*10000+gain;
            else if(capture) score=5000000+price[p.victim(m)]*16-price[p.board[from(m)]%6]+gain;
            else if(m==h.killers[ply][0]) score=3000000;
            else if(m==h.killers[ply][1]) score=2900000;
            else if(m==reply) score=2800000;
            else score=historyValue(m,ply);
            if(!ply && id && m!=ttMove) score+=int((unsigned(m)*unsigned(31+id*37))%127);
            picker.moves[picker.n++]={m,score,gain};
        }
    }
    void play(Move m,int ply,Undo& u) {
        stack[ply]={m,p.board[from(m)]};
        p.makeMove(m,u);
    }
    int qsearch(int alpha,int beta,int ply) {
        if(!enter(ply)) return 0;
        U64 checks=p.checkers();
        bool draw=drawn(ply);
        if(draw || ply>=MAX_PLY-1) return terminal(ply,checks,draw);
        Moves moves;
        bool justNoisy=!checks && freePush();
        if(!justNoisy) {
            p.generate(moves,checks);
            if(!moves.n) return checks ? -MATE+ply : 0;
        }
        int stand=-INF,best=-INF;
        if(!checks) {
            stand=h.corrected(p,evaluate(p)); best=stand;
            if(stand>=beta) return stand;
            alpha=std::max(alpha,stand);
            if(justNoisy) p.generate(moves,0,true);
        }
        MovePicker picker;
        order(moves,picker,ply,0,!checks);
        for(int i=0;i<picker.n;++i) {
            Ranked rm=picker.next(i);
            Move m=rm.move;
            if(!checks && p.capture(m)) {
                if(rm.gain<0) continue;
                if(!promotes(m) && stand+price[p.victim(m)]+160<alpha) continue;
            }
            Undo u; play(m,ply,u);
            int score=-qsearch(-beta,-alpha,ply+1);
            p.unmakeMove(m,u);
            if(session.halted()) return 0;
            best=std::max(score,best);
            if(score>alpha) {
                alpha=score; updatePV(ply,m);
                if(alpha>=beta) break;
            }
        }
        return best;
    }
    int search(int depth,int alpha,int beta,int ply,bool pv,bool canNull,Move excluded=0) {
        if(depth<=0) return qsearch(alpha,beta,ply);
        if(!enter(ply)) return 0;
        const bool root=ply==0;
        const U64 checks=p.checkers();
        bool draw=!root && drawn(ply);
        if(draw || ply>=MAX_PLY-1) return terminal(ply,checks,draw);
        if(!root) {
            alpha=std::max(alpha,-MATE+ply);
            beta=std::min(beta,MATE-ply-1);
            if(alpha>=beta) return alpha;
        }
        if(checks && !excluded && ply<2*iteration+6) ++depth;
        depth=std::min(depth,MAX_PLY-1-ply);
        const int originalAlpha=alpha;
        Entry e=excluded ? Entry{} : tt.probe(p.st.key,ply);
        if(!pv && canNull && e.depth>=depth && p.st.half<90 &&
           (e.bound==BOUND_EXACT || (e.bound==BOUND_LOWER && e.score>=beta) ||
            (e.bound==BOUND_UPPER && e.score<=alpha))) return e.score;
        if(depth>=4 && !e.move && !excluded && !checks) --depth;
        int raw=checks ? 0 : evaluate(p),eval=h.corrected(p,raw);
        const bool prune=!pv && !checks && !excluded && canNull && std::abs(beta)<MATE_BOUND;
        Moves moves;
        if(prune && !freePush()) {
            p.generate(moves,checks);
            if(!moves.n) return 0;
        }
        if(prune) {
            if(depth<=7 && eval-80*depth>=beta) return eval;
            if(depth<=2 && eval+300*depth<=alpha) return qsearch(alpha,beta,ply);
            U64 nonPawns=p.sideBB[p.stm]&~(p.pieces(p.stm,PAWN)|p.pieces(p.stm,KING));
            if(depth>=3 && nonPawns && eval>=beta && ply && stack[ply-1].m) {
                int R=3+depth/6+std::min(3,(eval-beta)/200);
                State old=p.makeNull(); stack[ply]={0,0};
                int score=-search(depth-R,-beta,-beta+1,ply+1,false,false);
                p.unmakeNull(old);
                if(session.halted()) return 0;
                if(score>=beta) {
                    if(score>=MATE_BOUND) score=beta;
                    if(depth<9 && p.st.phase>8 && multiple(nonPawns)) return score;
                    int verify=search(std::max(1,depth-R),beta-1,beta,ply,false,false);
                    pvLength[ply]=0;
                    if(session.halted()) return 0;
                    if(verify>=beta) return score;
                }
            }
        }
        if(!moves.n) p.generate(moves,checks);
        if(!moves.n) return checks ? -MATE+ply : 0;
        MovePicker picker;
        order(moves,picker,ply,e.move,false);
        if(prune && depth>=5 && beta+200<MATE_BOUND) {
            const int bound=beta+200;
            for(int i=0;i<picker.n;++i) {
                Ranked rm=picker.moves[i];
                if(!p.capture(rm.move) || rm.gain<0) continue;
                Undo u; play(rm.move,ply,u);
                int score=-search(depth-4,-bound,-bound+1,ply+1,false,true);
                p.unmakeMove(rm.move,u);
                if(session.halted()) return 0;
                if(score>=bound) {
                    tt.store(p.st.key,rm.move,score,depth-3,BOUND_LOWER,ply);
                    return score;
                }
            }
        }
        int extension=0;
        if(!root && !excluded && depth>=8 && e.move && (e.bound==BOUND_LOWER || e.bound==BOUND_EXACT) &&
           e.depth>=depth-3 && std::abs(e.score)<MATE_BOUND && ply<2*iteration+4) {
            int threshold=e.score-2*depth;
            int alternatives=search((depth-1)/2,threshold-1,threshold,ply,false,false,e.move);
            pvLength[ply]=0;
            if(session.halted()) return 0;
            if(alternatives<threshold) extension=alternatives<threshold-64 && !pv ? 2 : 1;
        }
        int best=-INF,searched=0,nQuiet=0;
        Move bestMove=0,quiets[MAX_MOVES];
        for(int i=0;i<picker.n;++i) {
            Move m=picker.next(i).move;
            if(m==excluded) continue;
            bool quiet=p.quiet(m),preferred=quiet && special(m,ply);
            int hist=quiet ? historyValue(m,ply) : 0;
            Undo u; play(m,ply,u);
            bool givesCheck=p.checkers()!=0;
            if(prune && depth<=6 && searched && best>-MATE_BOUND && quiet && !preferred &&
               !givesCheck && flag(m)!=CASTLE && m!=e.move) {
                bool late=nQuiet>=3+depth*depth && hist<512;
                bool futile=nQuiet>=1 && eval+95+105*depth+hist/8<=alpha;
                if(late || futile) { p.unmakeMove(m,u); continue; }
            }
            tt.prefetch(p.st.key);
            int child=depth-1+(m==e.move ? extension : 0),score;
            if(!searched) score=-search(child,-beta,-alpha,ply+1,pv,true);
            else {
                int reduction=0;
                if(quiet && depth>=3 && searched>=2 && m!=e.move) {
                    reduction=LMR[depth][searched+1]-int(pv)-int(checks!=0)-int(givesCheck)-int(preferred)-hist/512;
                    reduction=std::clamp(reduction,0,child-1);
                }
                score=-search(child-reduction,-alpha-1,-alpha,ply+1,false,true);
                if(reduction && score>alpha) score=-search(child,-alpha-1,-alpha,ply+1,false,true);
                if(pv && score>alpha && score<beta) score=-search(child,-beta,-alpha,ply+1,true,true);
            }
            p.unmakeMove(m,u);
            if(session.halted()) return 0;
            ++searched;
            if(score>best) { best=score; bestMove=m; }
            if(score>alpha) {
                alpha=score; updatePV(ply,m);
                if(alpha>=beta) {
                    if(quiet && !excluded) cutoff(m,ply,depth,quiets,nQuiet);
                    break;
                }
            }
            if(quiet) quiets[nQuiet++]=m;
        }
        if(!searched) return excluded ? -MATE+ply : 0;
        if(!excluded && !(root && session.limits.restricted)) {
            int bound=best>=beta ? BOUND_LOWER : (best<=originalAlpha ? BOUND_UPPER : BOUND_EXACT);
            tt.store(p.st.key,bestMove,best,depth,bound,ply);
            if(!checks && p.quiet(bestMove) && std::abs(best)<MATE_BOUND &&
               (bound==BOUND_EXACT || (bound==BOUND_LOWER && best>eval) || (bound==BOUND_UPPER && best<eval)))
                h.correct(p,best-raw,depth);
        }
        return best;
    }
    void report(int depth,int score) const {
        U64 nodes=session.nodes();
        double seconds=std::chrono::duration<double>(Clock::now()-session.start).count();
        std::ostringstream out;
        out<<"info depth "<<depth<<" seldepth "<<selDepth<<" score ";
        if(std::abs(score)>=MATE_BOUND) out<<"mate "<<((score<0 ? -1 : 1)*((MATE-std::abs(score)+1)/2));
        else out<<"cp "<<score;
        out<<" nodes "<<nodes<<" nps "<<nps(nodes,seconds)<<" hashfull "<<tt.hashfull()
           <<" time "<<Millis(1000*seconds)<<" pv";
        for(int i=0;i<pvLength[0];++i) out<<' '<<uciMove(pvTable[0][i],session.options.frc);
        send(out.str());
    }
public:
    Searcher(const Position& root,const std::vector<U64>& keys,History& history,TranspositionTable& table,
             Session& control,int number):p(root),gameKeys(keys),h(history),tt(table),session(control),id(number) {}
    Result run() {
        const Limits& limits=session.limits;
        Result result;
        Moves list; p.generate(list,p.checkers());
        for(int i=0;i<list.n;++i) if(limits.allowed(list.list[i])) { result.best=list.list[i]; break; }
        pathKeys[0]=p.st.key;
        if(!result.best || drawn(0)) {
            if(!list.n && p.checkers()) result.score=-MATE;
            if(result.best) { pvTable[0][0]=result.best; pvLength[0]=1; }
            if(!id) report(0,result.score);
            return result;
        }
        const bool forced=session.adaptive && list.n==1;
        int stable=0;
        for(int depth=1+id%3;depth<=limits.depth && !session.halted();++depth) {
            iteration=depth; selDepth=0;
            int delta=20,alpha=-INF,beta=INF,score=0;
            if(depth>=4) { alpha=result.score-delta; beta=result.score+delta; }
            for(;;) {
                score=search(depth,alpha,beta,0,true,false);
                if(session.halted() || (score>alpha && score<beta)) break;
                delta*=2;
                if(delta>=2000) { alpha=-INF; beta=INF; }
                else if(score<=alpha) alpha=std::max(-INF,alpha-delta);
                else beta=std::min(INF,beta+delta);
            }
            if(session.halted()) break;
            bool changed=pvLength[0] && result.best!=pvTable[0][0];
            bool volatilePV=depth>1 && (changed || score<result.score-40);
            stable=!changed && std::abs(score-result.score)<=15 ? stable+1 : 1;
            result.score=score;
            if(pvLength[0]) result.best=pvTable[0][0];
            result.ponder=pvLength[0]>1 ? pvTable[0][1] : Move(0);
            if(!id) {
                report(depth,score);
                if(session.timeToStop(stable,volatilePV)) break;
                if(limits.mate && score>=MATE-2*limits.mate) break;
            }
            if(forced && !session.signals.pondering.load()) break;
        }
        return result;
    }
};

struct ThreadGroup {
    std::vector<std::thread> threads;
    ThreadGroup() { threads.reserve(64); }
    void join() { for(auto& t:threads) if(t.joinable()) t.join(); }
    ~ThreadGroup() { join(); }
};
struct Perft {
    Signals& signals;
    U64 visits=0;
    bool overflow=false;
    U64 count(Position& p,int depth) {
        if(!depth) return 1;
        if((++visits&1023)==0 && signals.stopped.load(relaxed)) return 0;
        Moves ml; p.generate(ml,p.checkers());
        if(depth==1) return U64(ml.n);
        U64 total=0;
        for(int i=0;i<ml.n;++i) {
            Move m=ml.list[i];
            Undo u; p.makeMove(m,u);
            U64 sub=count(p,depth-1);
            p.unmakeMove(m,u);
            if(signals.stopped.load(relaxed) || overflow) return 0;
            total+=sub;
            if(total<sub) { overflow=true; return 0; }
        }
        return total;
    }
    void run(Position p,int depth,bool divide,bool frc) {
        if(depth<0 || depth>64) { send("info string Expected perft depth 0..64"); return; }
        auto start=Clock::now();
        U64 nodes=0;
        std::ostringstream out;
        if(!divide || !depth) nodes=count(p,depth);
        else {
            Moves ml; p.generate(ml,p.checkers());
            for(int i=0;i<ml.n;++i) {
                Move m=ml.list[i];
                Undo u; p.makeMove(m,u);
                U64 sub=count(p,depth-1);
                p.unmakeMove(m,u);
                if(signals.stopped.load(relaxed) || overflow) break;
                nodes+=sub;
                if(nodes<sub) { overflow=true; break; }
                out<<uciMove(m,frc)<<": "<<sub<<'\n';
            }
        }
        double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        if(overflow) { send("info string perft exceeds 64-bit node count"); return; }
        if(signals.stopped.load(relaxed)) { send("info string perft stopped"); return; }
        out<<"Nodes searched: "<<nodes<<"\nTime: "<<std::fixed<<std::setprecision(6)<<seconds*1000
           <<" ms\nNPS: "<<nps(nodes,seconds);
        send(out.str());
    }
};
bool samePosition(const Position& a,const Position& b) {
    return a.board==b.board && a.stm==b.stm && std::equal(a.bb,a.bb+12,b.bb) &&
           std::equal(a.sideBB,a.sideBB+2,b.sideBB) && a.st.key==b.st.key && a.st.pawnKey==b.st.pawnKey &&
           a.st.rights==b.st.rights && a.st.ep==b.st.ep && a.st.phase==b.st.phase && a.st.mg==b.st.mg &&
           a.st.eg==b.st.eg && a.st.half==b.st.half && a.st.full==b.st.full;
}
bool traceMatches(const Position& p) {
    Trace trace;
    int score=evaluate<true>(p,&trace),mg=0,eg=0;
    for(int i=0;i<FEATURES;++i) {
        mg+=trace.count[i]*params.mg.weight(i); eg+=trace.count[i]*params.eg.weight(i);
    }
    int value=(mg*trace.phase+eg*(24-trace.phase))/24;
    return score==std::clamp(p.stm ? -value : value,-25000,25000) && score==evaluate(p);
}
void selfTest(Signals& signals,bool full) {
    struct Test { const char* fen; int depth; U64 expected; };
    const Test tests[]={
        {startFen,4,197281},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",3,97862},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",4,43238},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",3,9467},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",3,62379},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",3,89890},
        {"4k3/8/8/8/8/8/8/R1K4R w HA - 0 1",2,111},
        {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",1,7},
        {startFen,6,119060324},
        {"1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 9",6,191762235}
    };
    std::ostringstream info;
    int active=0;
    for(int s=0;s<64;++s) active+=int(rook[s].factor!=0)+int(bishop[s].factor!=0);
    info<<"Magic: "<<active<<"/128 in "<<std::fixed<<std::setprecision(3)<<magicMs<<" ms";
    send(info.str());
    bool ok=active==128;
    for(const auto& t:tests) {
        if(!full && t.depth>4) continue;
        Position p;
        if(!p.load(t.fen)) { send(std::string("FAIL FEN: ")+t.fen); ok=false; continue; }
        Position original=p;
        U64 actual=Perft{signals}.count(p,t.depth);
        if(signals.stopped.load()) { send("selftest stopped"); return; }
        bool good=t.expected==actual && samePosition(p,original) && traceMatches(p);
        Moves moves; p.generate(moves,p.checkers());
        for(int i=0;i<moves.n;++i) {
            Move m=moves.list[i]; Undo u; p.makeMove(m,u);
            Position clone;
            if(!clone.load(p.fen(true)) || !samePosition(clone,p) || !traceMatches(p)) good=false;
            p.unmakeMove(m,u);
            if(!samePosition(original,p)) good=false;
        }
        ok=ok && good;
        send(std::string(good ? "PASS " : "FAIL ")+"perft "+std::to_string(t.depth)+": "+std::to_string(actual)+
             " / "+std::to_string(t.expected)+"  "+t.fen);
    }
    struct CastleTest { const char* fen; const char* move; bool allowed; };
    const CastleTest castles[]={
        {"4k3/8/8/8/8/8/8/2RK2R1 w GC - 0 1","d1c1",true},
        {"4k3/8/8/8/8/8/8/2RK2R1 w KQ - 0 1","d1g1",true},
        {"4k3/8/8/8/8/8/8/4KR2 w F - 0 1","e1f1",true},
        {"4k3/8/8/8/8/8/8/rRK5 w B - 0 1","c1b1",false},
        {"4kr2/8/8/8/8/8/8/4K2R w H - 0 1","e1h1",false},
        {"2r2kr1/8/8/8/8/8/8/4K3 b gc - 0 1","f8g8",true}
    };
    for(const auto& t:castles) {
        Position p;
        if(!p.load(t.fen)) { ok=false; continue; }
        Move m=p.parseMove(t.move,true);
        bool good=(m && flag(m)==CASTLE)==t.allowed;
        if(m && good) {
            Position old=p,copy;
            Undo u; p.makeMove(m,u);
            good=copy.load(p.fen(true)) && samePosition(copy,p) && p.king(old.stm)==kingDest(from(m),to(m)) &&
                 p.board[rookDest(from(m),to(m))]==piece(old.stm,ROOK);
            p.unmakeMove(m,u); good=good && samePosition(p,old);
        }
        if(!good) { ok=false; send(std::string("FAIL Chess960 ")+t.move+" "+t.fen); }
    }
    Position battery;
    for(int xray=0;xray<2;++xray) {
        bool loaded=battery.load(xray ? "3r2k1/8/3r4/8/3p4/2P5/3Q4/6K1 w - - 0 1" : "6k1/8/3r4/8/3p4/2P5/3Q4/6K1 w - - 0 1");
        Move m=loaded ? battery.parseMove("c3d4",false) : Move(0);
        if(!m || see(battery,m)!=(xray ? 0 : price[PAWN])) { ok=false; send("FAIL SEE"); }
    }
    send(ok ? "selftest OK" : "selftest FAILED");
}

using Weights=std::array<double,2*FEATURES>;
struct Feature { std::uint16_t index; std::int16_t count; };
struct Sample { std::size_t begin,end; double mg,result,base; };
struct Gradient { Weights dx{}; double error=0; };
double epdResult(std::string text) {
    for(char& c:text) if(c=='[' || c==']' || c=='"' || c==';' || c==',' || c=='=') c=' ';
    std::istringstream in(text);
    std::string word;
    double found=-1;
    bool c9=false;
    while(in>>word) {
        if(word=="c9" || word=="C9") { c9=true; continue; }
        double value=-1;
        if(word=="1-0" || word=="1.0" || (c9 && word=="1")) value=1;
        if(word=="0-1" || word=="0.0" || (c9 && word=="0")) value=0;
        if(word=="1/2-1/2" || word=="0.5" || word==".5") value=0.5;
        if(value>=0) { if(c9) return value; found=value; }
        c9=false;
    }
    return found;
}
std::string formatParams(const EvalParams& trained) {
    std::ostringstream out;
    auto row=[&](const int* a,int n) {
        for(int j=0;j<n;++j) { if(j) out<<','; out<<a[j]; }
    };
    out<<"EvalParams params = {\n";
    for(const PhaseWeights* phase:{&trained.mg,&trained.eg}) {
        out<<"    {\n        {"; row(phase->material,6); out<<"},\n        {\n";
        for(int i=0;i<6;++i) {
            out<<"            {\n";
            for(int r=0;r<8;++r) {
                out<<"                "; row(phase->pst[i]+8*r,8); out<<(r<7 ? ",\n" : "\n");
            }
            out<<"            }"<<(i<5 ? ",\n" : "\n");
        }
        out<<"        },\n        {"; row(phase->term,TERM_COUNT); out<<"}\n    }";
        out<<(phase==&trained.mg ? ",\n" : "\n");
    }
    out<<"};";
    return out.str();
}
class Texel {
    std::vector<Sample> samples;
    std::vector<Feature> sparse;
    Signals& signals;
    int workers;
    static constexpr double scale=2.302585092994046/400.0;
    static double sigmoid(double e,double k) { return 1.0/(1.0+std::exp(-k*scale*e)); }
    double predict(const Sample& s,const Weights& w) const {
        double mg=0,eg=0;
        for(std::size_t j=s.begin;j<s.end;++j) {
            Feature f=sparse[j];
            mg+=f.count*w[f.index]; eg+=f.count*w[FEATURES+f.index];
        }
        return mg*s.mg+eg*(1-s.mg);
    }
    bool load(const std::string& path,const Weights& w) {
        std::ifstream in(path);
        if(!in) { send("info string Cannot open EPD file: "+path); return false; }
        std::string line;
        std::size_t skipped=0;
        while(std::getline(in,line)) {
            if(signals.stopped.load(relaxed)) return false;
            if(line.empty() || line[0]=='#') continue;
            std::istringstream is(line);
            std::string a,b,c,d,rest;
            if(!(is>>a>>b>>c>>d)) { ++skipped; continue; }
            std::getline(is,rest);
            double y=epdResult(rest);
            Position p;
            if(y<0 || !p.load(a+" "+b+" "+c+" "+d)) { ++skipped; continue; }
            Trace trace; evaluate<true>(p,&trace);
            Sample s{sparse.size(),0,trace.phase/24.0,y,0};
            for(int i=0;i<FEATURES;++i) if(trace.count[i])
                sparse.push_back({std::uint16_t(i),std::int16_t(trace.count[i])});
            s.end=sparse.size(); s.base=predict(s,w);
            samples.push_back(s);
        }
        send("info string Texel positions "+std::to_string(samples.size())+" skipped "+std::to_string(skipped));
        return !samples.empty();
    }
    double initialLoss(double k) const {
        double sum=0;
        for(std::size_t i=0;i<samples.size();++i) {
            if(!(i&4095) && signals.stopped.load(relaxed)) break;
            double delta=sigmoid(samples[i].base,k)-samples[i].result;
            sum+=delta*delta;
        }
        return sum/double(samples.size());
    }
    double bestK() const {
        constexpr double ratio=0.6180339887498948;
        double lo=0.001,hi=12.0,a=hi-ratio*(hi-lo),b=lo+ratio*(hi-lo);
        double fa=initialLoss(a),fb=initialLoss(b);
        for(int iter=0;iter<36 && !signals.stopped.load(relaxed);++iter) {
            if(fa<=fb) { hi=b; b=a; fb=fa; a=hi-ratio*(hi-lo); fa=initialLoss(a); }
            else { lo=a; a=b; fa=fb; b=lo+ratio*(hi-lo); fb=initialLoss(b); }
        }
        return (lo+hi)/2;
    }
    Gradient gradient(const Weights& w,double k) const {
        std::vector<Gradient> partial(workers);
        auto calc=[&](int id) {
            Gradient& g=partial[id];
            std::size_t begin=samples.size()*id/workers,end=samples.size()*(id+1)/workers;
            for(std::size_t i=begin;i<end;++i) {
                if(!(i&1023) && signals.stopped.load(relaxed)) return;
                const Sample& s=samples[i];
                double prediction=sigmoid(predict(s,w),k),diff=prediction-s.result;
                g.error+=diff*diff;
                double d=2*diff*prediction*(1-prediction)*k*scale;
                for(std::size_t j=s.begin;j<s.end;++j) {
                    Feature f=sparse[j];
                    g.dx[f.index]+=d*s.mg*f.count;
                    g.dx[FEATURES+f.index]+=d*(1-s.mg)*f.count;
                }
            }
        };
        ThreadGroup group;
        for(int i=1;i<workers;++i) group.threads.emplace_back(calc,i);
        calc(0); group.join();
        Gradient g;
        for(const auto& part:partial) {
            g.error+=part.error;
            for(int i=0;i<2*FEATURES;++i) g.dx[i]+=part.dx[i];
        }
        g.error/=double(samples.size());
        for(double& d:g.dx) d/=double(samples.size());
        return g;
    }
public:
    Texel(Signals& s,int threads):signals(s),workers(threads) {}
    bool run(const std::string& file,int epochs) {
        Weights weights{},first{},second{};
        for(int i=0;i<FEATURES;++i) {
            weights[i]=params.mg.weight(i); weights[i+FEATURES]=params.eg.weight(i);
        }
        if(!load(file,weights)) return false;
        workers=int(std::min<std::size_t>(workers,samples.size()));
        double k=bestK();
        if(signals.stopped.load()) return false;
        Gradient g=gradient(weights,k);
        std::ostringstream initial;
        initial<<std::setprecision(10)<<"info string Texel K "<<k<<" threads "<<workers<<" initial MSE "<<g.error;
        send(initial.str());
        double bestError=g.error,pow1=1,pow2=1;
        Weights best=weights;
        for(int epoch=1;epoch<=epochs;++epoch) {
            if(signals.stopped.load()) return false;
            pow1*=0.9; pow2*=0.999;
            double lr=0.8*(1.0-0.85*(epoch-1)/epochs);
            for(int i=0;i<2*FEATURES;++i) {
                first[i]=0.9*first[i]+0.1*g.dx[i];
                second[i]=0.999*second[i]+0.001*g.dx[i]*g.dx[i];
                double step=lr*(first[i]/(1-pow1))/(std::sqrt(second[i]/(1-pow2))+1e-8);
                weights[i]=std::clamp(weights[i]-step,-4096.0,4096.0);
            }
            g=gradient(weights,k);
            if(signals.stopped.load()) return false;
            if(g.error<bestError) { best=weights; bestError=g.error; }
            std::ostringstream progress;
            progress<<"info string epoch "<<epoch<<'/'<<epochs<<" MSE "<<std::setprecision(12)<<g.error;
            send(progress.str());
        }
        EvalParams trained=params;
        for(int i=0;i<FEATURES;++i) {
            trained.mg.weight(i)=int(std::lround(best[i]));
            trained.eg.weight(i)=int(std::lround(best[FEATURES+i]));
        }
        send(formatParams(trained));
        params=trained; refreshWeights();
        return true;
    }
};

std::string lower(std::string s) {
    for(char& c:s) if(c>='A' && c<='Z') c=char(c-'A'+'a');
    return s;
}
void identify() {
    send("id name Aegis 3.0\n"
         "id author Aegis Project\n"
         "option name Hash type spin default 64 min 1 max 2048\n"
         "option name Threads type spin default 1 min 1 max 64\n"
         "option name Move Overhead type spin default 50 min 0 max 5000\n"
         "option name UCI_Chess960 type check default false\n"
         "option name Clear Hash type button\nuciok");
}
struct Command {
    std::string line,name;
    Signals signals;
    bool search=false,unbounded=false,work=false;
    explicit Command(std::string text):line(std::move(text)) {
        std::istringstream in(line);
        in>>name; name=lower(name);
        if(name=="go") {
            std::string token;
            bool bounded=false;
            search=true;
            while(in>>token) {
                if(token=="perft") search=false;
                if(token=="ponder") signals.pondering.store(true);
                if(token=="infinite") unbounded=true;
                if(token=="depth" || token=="nodes" || token=="movetime" || token=="wtime" || token=="btime" || token=="mate") bounded=true;
            }
            unbounded=search && (unbounded || !bounded);
        }
        work=name=="go" || name=="tune" || name=="perft" || name=="divide" || name=="selftest";
    }
};
class Engine {
    Position root;
    std::vector<U64> gameKeys;
    Options options;
    TranspositionTable tt;
    std::vector<std::unique_ptr<History>> histories;
    void reset() {
        root.load(startFen);
        gameKeys.assign(1,root.st.key);
    }
    void prepare() {
        tt.resize(options.hash);
        histories.resize(options.threads);
        for(auto& h:histories) if(!h) h=std::make_unique<History>();
    }
    void setOption(std::istringstream& in) {
        std::string key,word,value;
        if(!(in>>word) || lower(word)!="name") return;
        while(in>>word && lower(word)!="value") {
            if(!key.empty()) key+=' ';
            key+=lower(word);
        }
        if(key=="clear hash") { tt.clear(); return; }
        if(!(in>>value)) return;
        if(key=="uci_chess960") { options.frc=lower(value)=="true" || value=="1"; return; }
        int n=0;
        if(!(std::istringstream(value)>>n)) return;
        if(key=="hash") {
            n=std::clamp(n,1,2048); tt.resize(n); options.hash=n;
        } else if(key=="threads") options.threads=std::clamp(n,1,64);
        else if(key=="move overhead") options.overhead=std::clamp(n,0,5000);
    }
    void setPosition(std::istringstream& in) {
        std::string type,word,fen;
        in>>type;
        if(type=="startpos") {
            fen=startFen;
            if(in>>word && word!="moves") { send("info string Expected moves"); return; }
        } else if(type=="fen") {
            while(in>>word && word!="moves") { fen+=word; fen+=' '; }
        } else { send("info string Expected startpos or fen"); return; }
        Position p;
        if(!p.load(fen)) { send("info string Invalid FEN"); return; }
        std::vector<U64> keys{p.st.key};
        while(in>>word) {
            Move m=p.parseMove(word,options.frc);
            if(!m) { send("info string Illegal move "+word); return; }
            Undo u; p.makeMove(m,u); keys.push_back(p.st.key);
        }
        root=p; gameKeys=std::move(keys);
    }
    void display() const {
        std::ostringstream out;
        for(int r=7;r>=0;--r) {
            out<<r+1<<"  ";
            for(int f=0;f<8;++f) out<<names[root.board[r*8+f]]<<' ';
            out<<'\n';
        }
        out<<"   a b c d e f g h\nFEN: "<<root.fen(options.frc)<<"\nCastling: "<<root.castling(options.frc)
           <<"\nZobrist: 0x"<<std::hex<<std::setfill('0')<<std::setw(16)<<root.st.key
           <<"\nPawn key: 0x"<<std::setw(16)<<root.st.pawnKey;
        send(out.str());
    }
    Limits parseLimits(std::istringstream& in,const Command& cmd) const {
        Limits l;
        l.infinite=cmd.unbounded;
        std::vector<std::string> words;
        for(std::string token;in>>token;) words.push_back(token);
        for(std::size_t i=0;i<words.size();++i) {
            const std::string& key=words[i];
            if(key=="infinite" || key=="ponder") continue;
            if(key=="searchmoves") {
                l.restricted=true;
                while(i+1<words.size()) {
                    Move m=root.parseMove(words[i+1],options.frc);
                    if(!m) break;
                    l.searchmoves.push_back(m); ++i;
                }
                continue;
            }
            if(i+1==words.size()) break;
            long long v=0;
            if(!(std::istringstream(words[i+1])>>v)) continue;
            ++i;
            Millis ms=std::clamp(v,0LL,1LL<<45);
            if(key=="wtime" || key=="btime") l.time[key=="btime"]=ms;
            else if(key=="winc" || key=="binc") l.inc[key=="binc"]=ms;
            else if(key=="movetime") l.movetime=ms;
            else if(key=="movestogo") l.movestogo=int(std::min<Millis>(ms,10000));
            else if(key=="depth") l.depth=int(std::clamp<Millis>(ms,1,MAX_PLY-2));
            else if(key=="nodes") l.nodes=U64(std::max(1LL,v));
            else if(key=="mate") l.mate=int(std::clamp<Millis>(ms,1,MAX_PLY/2));
        }
        if(l.mate) l.depth=std::min(l.depth,l.mate*2);
        return l;
    }
    void go(const Limits& limits,Signals& signals) {
        prepare(); tt.newSearch();
        Session session(options,limits,signals,root.stm);
        Searcher primary(root,gameKeys,*histories[0],tt,session,0);
        ThreadGroup group;
        for(int i=1;i<options.threads && !session.halted();++i) {
            try {
                group.threads.emplace_back([&,i] {
                    Searcher helper(root,gameKeys,*histories[i],tt,session,i);
                    helper.run();
                });
            } catch(const std::exception& e) {
                send(std::string("info string Cannot start helper: ")+e.what()); break;
            }
        }
        Result result=primary.run();
        session.finished.store(true);
        group.join();
        while((signals.pondering.load() || limits.infinite) && !signals.stopped.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::string reply="bestmove "+uciMove(result.best,options.frc);
        if(result.ponder) reply+=" ponder "+uciMove(result.ponder,options.frc);
        send(reply);
    }
public:
    Engine() { reset(); }
    void process(Command& cmd) {
        std::istringstream in(cmd.line);
        std::string word; in>>word;
        const std::string& name=cmd.name;
        if(name=="isready") { prepare(); send("readyok"); }
        else if(name=="setoption") setOption(in);
        else if(name=="ucinewgame") { tt.clear(); histories.clear(); reset(); }
        else if(name=="position") setPosition(in);
        else if(name=="d") display();
        else if(name=="eval") {
            int cp=root.insufficient() ? 0 : evaluate(root);
            send("Static evaluation: "+std::to_string(cp)+" cp (side to move)");
        } else if(cmd.search) go(parseLimits(in,cmd),cmd.signals);
        else if(name=="perft" || name=="divide" || name=="go") {
            if(name=="go") in>>word;
            int depth=0;
            if(in>>depth) Perft{cmd.signals}.run(root,depth,name!="perft",options.frc);
            else send("info string Expected a perft depth");
        } else if(name=="selftest") {
            in>>word; selfTest(cmd.signals,word=="full");
        } else if(name=="tune") {
            std::string file;
            int epochs=100;
            if(!(in>>std::quoted(file))) { send("info string Usage: tune <epd_path> [epochs]"); return; }
            if(in>>word) {
                if(!(std::istringstream(word)>>epochs) || epochs<1 || epochs>1000000) {
                    send("info string Invalid number of epochs"); return;
                }
            }
            int n=options.threads>1 ? options.threads : int(std::clamp(std::thread::hardware_concurrency(),2U,8U));
            std::string current=root.fen(true);
            if(Texel(cmd.signals,n).run(file,epochs)) {
                root.load(current); tt.clear(); histories.clear();
            } else if(cmd.signals.stopped.load()) send("info string Texel stopped");
        }
    }
};

// The input thread owns no board, hash or search history. Mutations are serialized
// on the coordinator; stop and ponderhit also work before a queued go starts.
class Dispatcher {
    using Request=std::shared_ptr<Command>;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Request> pending;
    Request active;
    bool closing=false;
    template<class F> void each(F fn) {
        if(active) fn(*active);
        for(const auto& cmd:pending) fn(*cmd);
    }
public:
    void run() {
        Engine engine;
        for(;;) {
            Request request;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock,[&]{ return closing || !pending.empty(); });
                if(pending.empty()) break;
                request=active=pending.front(); pending.pop_front();
            }
            try { engine.process(*request); }
            catch(const std::exception& ex) {
                send(std::string("info string Error: ")+ex.what());
                if(request->search) send("bestmove 0000");
                if(request->name=="isready") send("readyok");
            }
            std::lock_guard<std::mutex> lock(mutex);
            active.reset();
            if(closing && pending.empty()) cv.notify_all();
        }
    }
    bool submit(std::string line) {
        auto cmd=std::make_shared<Command>(std::move(line));
        if(cmd->name.empty()) return true;
        if(cmd->name=="quit") return false;
        if(cmd->name=="uci") { identify(); return true; }
        std::unique_lock<std::mutex> lock(mutex);
        if(cmd->name=="stop") {
            each([](Command& c) { if(c.work) c.signals.stopped.store(true); });
            return true;
        }
        if(cmd->name=="ponderhit") {
            each([](Command& c) { if(c.search) c.signals.ponderhit(); });
            return true;
        }
        if(cmd->name=="isready") {
            bool busy=false;
            each([&](Command& c) { busy=busy || c.work; });
            if(busy) { lock.unlock(); send("readyok"); return true; }
        }
        if(cmd->name=="go" || cmd->name=="position" || cmd->name=="ucinewgame") {
            each([](Command& c) {
                if(c.unbounded || c.signals.pondering.load()) c.signals.stopped.store(true);
            });
        }
        pending.push_back(std::move(cmd));
        lock.unlock(); cv.notify_one();
        return true;
    }
    void close(bool quit) {
        std::unique_lock<std::mutex> guard(mutex);
        closing=true;
        each([&](Command& c) {
            if(c.search && (quit || c.unbounded || c.signals.pondering.load())) c.signals.stopped.store(true);
        });
        cv.notify_one();
        if(quit && !cv.wait_for(guard,std::chrono::milliseconds(200),[&]{return !active && pending.empty();}))
            each([](Command& c) { if(c.work) c.signals.stopped.store(true); });
    }
};
} // namespace aegis

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    aegis::initialize();
    aegis::refreshWeights();
    aegis::Dispatcher dispatcher;
    std::thread coordinator([&]{ dispatcher.run(); });
    std::string line;
    bool quit=false;
    while(std::getline(std::cin,line)) {
        if(!dispatcher.submit(std::move(line))) { quit=true; break; }
    }
    dispatcher.close(quit);
    coordinator.join();
    return 0;
}