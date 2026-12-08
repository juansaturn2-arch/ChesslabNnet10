// =====================================================================
//  ChesslabNNet10  -  K7 ChessLab
//  CLPext 0.5 search on bitboards + K7 NNUE (K7NN nets) + Polyglot book
//  Single-file UCI chess engine, C++
//
//  WHAT IT IS
//   - board, move generation and the whole search come from CLPext 0.5
//     (fail-soft PVS, cut-node tracking, singular +2/-1 extensions, ProbCut,
//     razoring, null move with verification, history pruning, quiet SEE
//     pruning, 4-ply continuation history, pawn history, correction history,
//     4-way lockless TT that also stores the static eval, lazy SMP,
//     node-share time management + score-drop time from NNet9)
//   - the eval is your K7NN net (768 -> Hx2 SCReLU -> 1), code from NNet9:
//     AVX2 accumulator updates, AVX2 output layer, bit-identical to scalar,
//     lazy accumulator updates (only when a node really needs the eval)
//   - on top of the net: CLPext's endgame scale factors (opposite bishops,
//     rook endings on one wing, KRP vs KR with the king in front, wrong rook
//     pawn, no pawns + too little extra material), mop-up vs a bare king and
//     the KBN corner drive (UCI check box EndgameScale)
//   - no net loaded -> plays on CLPext 0.5's tuned handcrafted eval and says so
//   - embedded net + embedded Polyglot book (incbin), OwnBook/BookFile/
//     BookMaxPly/BookPick, weights.ini for tuned search values, eval cache
//
//  THREE BUILDS (same source, different flags) -- MSYS2 MinGW64:
//   1) bmi2   : Intel Haswell (2013) and newer, AMD Zen 3 (Ryzen 5000) and newer
//        g++ -O3 -march=haswell -static -pthread -Wa,-muse-unaligned-vector-move ChesslabNNet10.cpp -o ChesslabNNet10_bmi2.exe
//      (on your own PC you can use -march=native instead of -march=haswell)
//   2) avx2   : AMD Zen 1 / Zen 2 (Ryzen 1000-3000, PEXT is very slow there)
//        g++ -O3 -march=haswell -DNO_PEXT -static -pthread -Wa,-muse-unaligned-vector-move ChesslabNNet10.cpp -o ChesslabNNet10_avx2.exe
//   3) x86-64 : any 64-bit CPU (no AVX2, no PEXT; slowest)
//        g++ -O3 -march=x86-64 -mtune=generic -DNO_PEXT -static -pthread ChesslabNNet10.cpp -o ChesslabNNet10_x86-64.exe
//   clang works too (drop the -Wa flag, clang does not need it).
//   The -Wa flag avoids the MinGW gcc AVX stack-alignment crash (GCC bug 54412).
//
//  The net and the book are built into the exe: k7net.bin and k7Opennings.bin
//  must sit next to this .cpp when you compile. Elsewhere: add
//    -DK7_NET_FILE="\"D:/path/k7net.bin\""   -DK7_BOOK_FILE="\"D:/path/k7Opennings.bin\""
//  No embedding at all: -DK7_NO_EMBED (then set NetFile / BookFile in the GUI).
//
//  Console extras:  perft <d>   bench [d]   eval   d
//  Command line  :  ChesslabNNet10.exe bench [depth]     (for PGO builds)
//  Verify        :  perft 5 = 4865609 in every build
// =====================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <string>
#include <sstream>
#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#if defined(__BMI2__) && !defined(NO_PEXT)
  #define HAS_PEXT 1
#else
  #define HAS_PEXT 0
#endif
#if defined(__AVX2__) && !defined(K7_NO_SIMD)
  #define K7_AVX2 1
#else
  #define K7_AVX2 0
#endif
#if HAS_PEXT || K7_AVX2
  #include <immintrin.h>
#endif

using namespace std;
typedef uint64_t U64;
typedef uint16_t Move;

#define ENGINE_NAME "ChesslabNNet10"
#define ENGINE_AUTHOR "K7 ChessLab"
#if HAS_PEXT && K7_AVX2
  #define BUILD_TAG "bmi2 (PEXT + AVX2)"
#elif HAS_PEXT
  #define BUILD_TAG "bmi2 (PEXT, no AVX2)"
#elif K7_AVX2
  #define BUILD_TAG "avx2 (ray attacks + AVX2)"
#else
  #define BUILD_TAG "x86-64 (ray attacks, scalar net)"
#endif

static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int popcnt(U64 b) { return __builtin_popcountll(b); }
static inline int poplsb(U64 &b) { int s = __builtin_ctzll(b); b &= b - 1; return s; }
#define BIT(s) (1ULL << (s))

enum { WHITE, BLACK };
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
const int EMPTY = 12;
static inline int ptype(int pc) { return pc % 6; }

const U64 FILE_A = 0x0101010101010101ULL;
const U64 FILE_H = FILE_A << 7;
const U64 RANK_1 = 0xFFULL;
const U64 RANK_8 = 0xFFULL << 56;

// ---------------------------------------------------------------------
//  Attack tables
//  bmi2 build : PEXT lookups (one table read per slider)
//  other builds: plain ray attacks -- each direction stops at its first
//                blocker (lsb for up/right rays, msb for down/left rays).
//                No magic numbers, works on every CPU.
// ---------------------------------------------------------------------
U64 pawnAtt[2][64], knightAtt[64], kingAtt[64];
U64 fileMask[64], adjFiles[64], passedMask[2][64], forwardFile[2][64];

static U64 slide(int s, U64 occ, const int *dr, const int *df, int nd = 4) {
    U64 a = 0; int r0 = s >> 3, f0 = s & 7;
    for (int d = 0; d < nd; d++) {
        int r = r0 + dr[d], f = f0 + df[d];
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            a |= BIT(r * 8 + f);
            if (occ & BIT(r * 8 + f)) break;
            r += dr[d]; f += df[d];
        }
    }
    return a;
}

#if HAS_PEXT
U64 rookMask[64], bishopMask[64];
U64 rookTable[102400], bishopTable[5248];
U64 *rookPtr[64], *bishopPtr[64];
static inline U64 rookAttacks(int s, U64 occ) { return rookPtr[s][_pext_u64(occ, rookMask[s])]; }
static inline U64 bishopAttacks(int s, U64 occ) { return bishopPtr[s][_pext_u64(occ, bishopMask[s])]; }
#else
// rays[dir][sq]: 0 N, 1 E, 2 NE, 3 NW (square numbers grow) / 4 S, 5 W, 6 SW, 7 SE (shrink)
U64 rays[8][64];
static inline U64 rayUp(int d, int s, U64 occ) {
    U64 a = rays[d][s], b = a & occ;
    return b ? a ^ rays[d][lsb(b)] : a;
}
static inline U64 rayDown(int d, int s, U64 occ) {
    U64 a = rays[d][s], b = a & occ;
    return b ? a ^ rays[d][msb(b)] : a;
}
static inline U64 rookAttacks(int s, U64 occ) {
    return rayUp(0, s, occ) | rayUp(1, s, occ) | rayDown(4, s, occ) | rayDown(5, s, occ);
}
static inline U64 bishopAttacks(int s, U64 occ) {
    return rayUp(2, s, occ) | rayUp(3, s, occ) | rayDown(6, s, occ) | rayDown(7, s, occ);
}
#endif
static inline U64 queenAttacks(int s, U64 occ) { return rookAttacks(s, occ) | bishopAttacks(s, occ); }

static void initAttacks() {
    static const int rdr[4] = {1, -1, 0, 0}, rdf[4] = {0, 0, 1, -1};
    static const int bdr[4] = {1, 1, -1, -1}, bdf[4] = {1, -1, 1, -1};
    static const int nr[8] = {2, 2, -2, -2, 1, 1, -1, -1}, nf[8] = {1, -1, 1, -1, 2, -2, 2, -2};
#if HAS_PEXT
    int roff = 0, boff = 0;
#else
    static const int ydr[8] = {1, 0, 1, 1, -1, 0, -1, -1}, ydf[8] = {0, 1, 1, -1, 0, -1, -1, 1};
#endif
    for (int s = 0; s < 64; s++) {
        int r = s >> 3, f = s & 7;
        pawnAtt[0][s] = pawnAtt[1][s] = 0;
        if (r < 7) { if (f > 0) pawnAtt[0][s] |= BIT(s + 7); if (f < 7) pawnAtt[0][s] |= BIT(s + 9); }
        if (r > 0) { if (f > 0) pawnAtt[1][s] |= BIT(s - 9); if (f < 7) pawnAtt[1][s] |= BIT(s - 7); }
        knightAtt[s] = kingAtt[s] = 0;
        for (int i = 0; i < 8; i++) {
            int rr = r + nr[i], ff = f + nf[i];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) knightAtt[s] |= BIT(rr * 8 + ff);
        }
        for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
            if (!dr && !df) continue;
            int rr = r + dr, ff = f + df;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) kingAtt[s] |= BIT(rr * 8 + ff);
        }
#if HAS_PEXT
        U64 edges = ((RANK_1 | RANK_8) & ~(RANK_1 << (8 * r))) | ((FILE_A | FILE_H) & ~(FILE_A << f));
        rookMask[s] = slide(s, 0, rdr, rdf) & ~edges;
        bishopMask[s] = slide(s, 0, bdr, bdf) & ~(RANK_1 | RANK_8 | FILE_A | FILE_H);
        rookPtr[s] = rookTable + roff; bishopPtr[s] = bishopTable + boff;
        U64 sub = 0;
        do { rookPtr[s][_pext_u64(sub, rookMask[s])] = slide(s, sub, rdr, rdf); sub = (sub - rookMask[s]) & rookMask[s]; } while (sub);
        sub = 0;
        do { bishopPtr[s][_pext_u64(sub, bishopMask[s])] = slide(s, sub, bdr, bdf); sub = (sub - bishopMask[s]) & bishopMask[s]; } while (sub);
        roff += 1 << popcnt(rookMask[s]); boff += 1 << popcnt(bishopMask[s]);
#else
        (void)rdr; (void)rdf; (void)bdr; (void)bdf;
        for (int d = 0; d < 8; d++) rays[d][s] = slide(s, 0, &ydr[d], &ydf[d], 1);
#endif

        fileMask[s] = FILE_A << f;
        adjFiles[s] = (f > 0 ? FILE_A << (f - 1) : 0) | (f < 7 ? FILE_A << (f + 1) : 0);
        U64 upW = 0, upB = 0;
        for (int rr = r + 1; rr < 8; rr++) upW |= RANK_1 << (8 * rr);
        for (int rr = r - 1; rr >= 0; rr--) upB |= RANK_1 << (8 * rr);
        forwardFile[0][s] = fileMask[s] & upW; forwardFile[1][s] = fileMask[s] & upB;
        passedMask[0][s] = (fileMask[s] | adjFiles[s]) & upW;
        passedMask[1][s] = (fileMask[s] | adjFiles[s]) & upB;
    }
#if !HAS_PEXT
    // self-check: rays must give exactly the slow slider's attacks
    U64 rng = 0x1234567ULL;
    for (int i = 0; i < 2000; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        U64 occ = rng & (rng >> 3);
        int s = i & 63;
        if (rookAttacks(s, occ) != slide(s, occ, rdr, rdf) || bishopAttacks(s, occ) != slide(s, occ, bdr, bdf)) {
            printf("info string FATAL: ray attack self-check failed\n"); exit(1);
        }
    }
#endif
}

// ---------------------------------------------------------------------
//  Zobrist
// ---------------------------------------------------------------------
U64 zPiece[12][64], zSide, zCastle[16], zEp[8];
static U64 rngState = 0x9E3779B97F4A7C15ULL;
static U64 rnd64() { rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27; return rngState * 2685821657736338717ULL; }
static void initZobrist() {
    for (int p = 0; p < 12; p++) for (int s = 0; s < 64; s++) zPiece[p][s] = rnd64();
    zSide = rnd64();
    for (int i = 0; i < 16; i++) zCastle[i] = rnd64();
    for (int i = 0; i < 8; i++) zEp[i] = rnd64();
}

// ---------------------------------------------------------------------
//  Position (copy-make)
// ---------------------------------------------------------------------
// Move: from(6) | to(6)<<6 | flag(4)<<12
enum { F_QUIET = 0, F_DOUBLE = 1, F_OO = 2, F_OOO = 3, F_CAP = 4, F_EP = 5,
       F_PN = 8, F_PB = 9, F_PR = 10, F_PQ = 11, F_PCN = 12, F_PCB = 13, F_PCR = 14, F_PCQ = 15 };
static inline int mFrom(Move m) { return m & 63; }
static inline int mTo(Move m) { return (m >> 6) & 63; }
static inline int mFlag(Move m) { return m >> 12; }
static inline bool isCap(Move m) { return (m >> 12) & 4; }
static inline bool isPromo(Move m) { return (m >> 12) & 8; }
static inline int promoType(Move m) { return ((m >> 12) & 3) + KNIGHT; }
static inline Move mkMove(int f, int t, int fl) { return (Move)(f | (t << 6) | (fl << 12)); }

// Which pieces the last move took off / put on the board (kings included):
// the net accumulator of a child = parent - removed rows + added rows.
struct Dirty { uint8_t nr, na, rp[2], rs[2], ap[2], as[2]; };

struct Pos {
    U64 bb[12];
    U64 occ[2];
    U64 all;
    uint8_t sq[64];
    int side, ep, castle, half;
    U64 key;
    U64 pawnKey;
    Dirty dirty;        // net feature changes of the move that led here
};

int castleMask[64];

static inline void addPiece(Pos &p, int pc, int s) {
    p.bb[pc] |= BIT(s); p.occ[pc / 6] |= BIT(s); p.all |= BIT(s); p.sq[s] = pc; p.key ^= zPiece[pc][s];
    if (pc % 6 == PAWN) p.pawnKey ^= zPiece[pc][s];
}
static inline void remPiece(Pos &p, int s) {
    int pc = p.sq[s];
    p.bb[pc] ^= BIT(s); p.occ[pc / 6] ^= BIT(s); p.all ^= BIT(s); p.sq[s] = EMPTY; p.key ^= zPiece[pc][s];
    if (pc % 6 == PAWN) p.pawnKey ^= zPiece[pc][s];
}
static inline void movPiece(Pos &p, int f, int t) {
    int pc = p.sq[f]; U64 ft = BIT(f) | BIT(t);
    p.bb[pc] ^= ft; p.occ[pc / 6] ^= ft; p.all ^= ft; p.sq[t] = pc; p.sq[f] = EMPTY;
    p.key ^= zPiece[pc][f] ^ zPiece[pc][t];
    if (pc % 6 == PAWN) p.pawnKey ^= zPiece[pc][f] ^ zPiece[pc][t];
}

static inline bool attacked(const Pos &p, int s, int by) {
    const U64 *b = p.bb + by * 6;
    if (pawnAtt[by ^ 1][s] & b[PAWN]) return true;
    if (knightAtt[s] & b[KNIGHT]) return true;
    if (kingAtt[s] & b[KING]) return true;
    if (bishopAttacks(s, p.all) & (b[BISHOP] | b[QUEEN])) return true;
    if (rookAttacks(s, p.all) & (b[ROOK] | b[QUEEN])) return true;
    return false;
}
static inline U64 attackersTo(const Pos &p, int s, U64 occ) {
    return (pawnAtt[1][s] & p.bb[PAWN]) | (pawnAtt[0][s] & p.bb[6 + PAWN]) |
           (knightAtt[s] & (p.bb[KNIGHT] | p.bb[6 + KNIGHT])) |
           (kingAtt[s] & (p.bb[KING] | p.bb[6 + KING])) |
           (bishopAttacks(s, occ) & (p.bb[BISHOP] | p.bb[6 + BISHOP] | p.bb[QUEEN] | p.bb[6 + QUEEN])) |
           (rookAttacks(s, occ) & (p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN]));
}
static inline int kingSq(const Pos &p, int c) { return lsb(p.bb[c * 6 + KING]); }
static inline bool inCheck(const Pos &p) { return attacked(p, kingSq(p, p.side), p.side ^ 1); }

static bool makeMove(const Pos &p, Move m, Pos &n) {
    n = p;
    int f = mFrom(m), t = mTo(m), fl = mFlag(m);
    int us = p.side, them = us ^ 1;
    int pc = p.sq[f];
    Dirty &dd = n.dirty;
    dd.nr = dd.na = 0;
    if (n.ep != 64) { n.key ^= zEp[n.ep & 7]; n.ep = 64; }
    n.key ^= zCastle[n.castle];
    n.half++;
    if (fl == F_EP) {
        int cs = t + (us == WHITE ? -8 : 8);
        dd.rp[dd.nr] = n.sq[cs]; dd.rs[dd.nr++] = cs;
        remPiece(n, cs);
    } else if (fl & 4) {
        dd.rp[dd.nr] = n.sq[t]; dd.rs[dd.nr++] = t;
        remPiece(n, t);
    }
    if ((fl & 4) || ptype(pc) == PAWN) n.half = 0;
    dd.rp[dd.nr] = pc; dd.rs[dd.nr++] = f;
    movPiece(n, f, t);
    if (fl & 8) { remPiece(n, t); addPiece(n, us * 6 + promoType(m), t); dd.ap[dd.na] = us * 6 + promoType(m); dd.as[dd.na++] = t; }
    else {
        dd.ap[dd.na] = pc; dd.as[dd.na++] = t;
        if (fl == F_DOUBLE) {
            int e = (f + t) >> 1;
            if (pawnAtt[us][e] & p.bb[them * 6 + PAWN]) { n.ep = e; n.key ^= zEp[e & 7]; }
        } else if (fl == F_OO || fl == F_OOO) {
            int rf = fl == F_OO ? f + 3 : f - 4, rt = fl == F_OO ? f + 1 : f - 1;
            dd.rp[dd.nr] = us * 6 + ROOK; dd.rs[dd.nr++] = rf;
            dd.ap[dd.na] = us * 6 + ROOK; dd.as[dd.na++] = rt;
            movPiece(n, rf, rt);
        }
    }
    n.castle &= castleMask[f] & castleMask[t];
    n.key ^= zCastle[n.castle];
    n.side = them; n.key ^= zSide;
    return !attacked(n, kingSq(n, us), them);
}
static void makeNull(const Pos &p, Pos &n) {
    n = p;
    n.dirty.nr = n.dirty.na = 0;
    if (n.ep != 64) { n.key ^= zEp[n.ep & 7]; n.ep = 64; }
    n.side ^= 1; n.key ^= zSide; n.half = 0;
}

static const char *PIECE_CH = "PNBRQKpnbrqk";
static bool setFen(Pos &p, const string &fen) {
    memset(&p, 0, sizeof(p));
    for (int i = 0; i < 64; i++) p.sq[i] = EMPTY;
    istringstream ss(fen);
    string board, stm, cas, ep; int half = 0, full = 1;
    ss >> board >> stm >> cas >> ep >> half >> full;
    int r = 7, f = 0;
    for (char c : board) {
        if (c == '/') { r--; f = 0; }
        else if (isdigit(c)) f += c - '0';
        else { const char *q = strchr(PIECE_CH, c); if (!q) return false; addPiece(p, (int)(q - PIECE_CH), r * 8 + f); f++; }
    }
    p.side = (stm == "b") ? BLACK : WHITE;
    p.castle = 0;
    for (char c : cas) { if (c == 'K') p.castle |= 1; if (c == 'Q') p.castle |= 2; if (c == 'k') p.castle |= 4; if (c == 'q') p.castle |= 8; }
    p.ep = 64;
    if (ep.size() == 2) {
        int e = (ep[1] - '1') * 8 + (ep[0] - 'a');
        if (pawnAtt[p.side ^ 1][e] & p.bb[p.side * 6 + PAWN]) p.ep = e;
    }
    p.half = half;
    p.key = 0;
    for (int s = 0; s < 64; s++) if (p.sq[s] != EMPTY) p.key ^= zPiece[p.sq[s]][s];
    if (p.side == BLACK) p.key ^= zSide;
    p.key ^= zCastle[p.castle];
    if (p.ep != 64) p.key ^= zEp[p.ep & 7];
    return true;
}

static string sqName(int s) { string r; r += char('a' + (s & 7)); r += char('1' + (s >> 3)); return r; }
static string moveStr(Move m) {
    if (!m) return "0000";
    string r = sqName(mFrom(m)) + sqName(mTo(m));
    if (isPromo(m)) r += "nbrq"[promoType(m) - KNIGHT];
    return r;
}

// ---------------------------------------------------------------------
//  Move generation (pseudo-legal; legality checked in makeMove)
// ---------------------------------------------------------------------
struct MoveList { Move m[256]; int s[256]; int n = 0; inline void add(Move x) { m[n++] = x; } };

static void genMoves(const Pos &p, MoveList &ml, bool capsOnly) {
    int us = p.side, them = us ^ 1;
    U64 own = p.occ[us], enemy = p.occ[them], all = p.all;
    // pawns
    U64 pawns = p.bb[us * 6 + PAWN];
    int up = us == WHITE ? 8 : -8;
    while (pawns) {
        int s = poplsb(pawns);
        int r = s >> 3;
        bool promoRank = us == WHITE ? r == 6 : r == 1;
        bool startRank = us == WHITE ? r == 1 : r == 6;
        int t = s + up;
        if (!(all & BIT(t))) {
            if (promoRank) {
                ml.add(mkMove(s, t, F_PQ));
                if (!capsOnly) { ml.add(mkMove(s, t, F_PN)); ml.add(mkMove(s, t, F_PR)); ml.add(mkMove(s, t, F_PB)); }
            } else if (!capsOnly) {
                ml.add(mkMove(s, t, F_QUIET));
                if (startRank && !(all & BIT(t + up))) ml.add(mkMove(s, t + up, F_DOUBLE));
            }
        }
        U64 a = pawnAtt[us][s] & enemy;
        while (a) {
            int tt = poplsb(a);
            if (promoRank) {
                ml.add(mkMove(s, tt, F_PCQ));
                if (!capsOnly) { ml.add(mkMove(s, tt, F_PCN)); ml.add(mkMove(s, tt, F_PCR)); ml.add(mkMove(s, tt, F_PCB)); }
            } else ml.add(mkMove(s, tt, F_CAP));
        }
        if (p.ep != 64 && (pawnAtt[us][s] & BIT(p.ep))) ml.add(mkMove(s, p.ep, F_EP));
    }
    U64 targetMask = capsOnly ? enemy : ~own;
    for (int pt = KNIGHT; pt <= KING; pt++) {
        U64 b = p.bb[us * 6 + pt];
        while (b) {
            int s = poplsb(b);
            U64 a;
            switch (pt) {
                case KNIGHT: a = knightAtt[s]; break;
                case BISHOP: a = bishopAttacks(s, all); break;
                case ROOK: a = rookAttacks(s, all); break;
                case QUEEN: a = queenAttacks(s, all); break;
                default: a = kingAtt[s]; break;
            }
            a &= targetMask;
            while (a) { int t = poplsb(a); ml.add(mkMove(s, t, (enemy & BIT(t)) ? F_CAP : F_QUIET)); }
        }
    }
    if (!capsOnly) {
        if (us == WHITE) {
            if ((p.castle & 1) && !(all & 0x60ULL) && !attacked(p, 4, them) && !attacked(p, 5, them) && !attacked(p, 6, them))
                ml.add(mkMove(4, 6, F_OO));
            if ((p.castle & 2) && !(all & 0x0EULL) && !attacked(p, 4, them) && !attacked(p, 3, them) && !attacked(p, 2, them))
                ml.add(mkMove(4, 2, F_OOO));
        } else {
            if ((p.castle & 4) && !(all & (0x60ULL << 56)) && !attacked(p, 60, them) && !attacked(p, 61, them) && !attacked(p, 62, them))
                ml.add(mkMove(60, 62, F_OO));
            if ((p.castle & 8) && !(all & (0x0EULL << 56)) && !attacked(p, 60, them) && !attacked(p, 59, them) && !attacked(p, 58, them))
                ml.add(mkMove(60, 58, F_OOO));
        }
    }
}

static U64 perft(const Pos &p, int d) {
    MoveList ml; genMoves(p, ml, false);
    U64 n = 0; Pos c;
    for (int i = 0; i < ml.n; i++) {
        if (!makeMove(p, ml.m[i], c)) continue;
        n += d <= 1 ? 1 : perft(c, d - 1);
    }
    return n;
}

// ---------------------------------------------------------------------
//  Evaluation
//  Everything the eval uses lives in one array, TP[], so the Texel tuner can
//  fit it all:  scalar weights (WEIGHT_LIST)  +  piece-square tables  +
//  passed-pawn tables.  Pextweights.txt / Pexttables.txt next to the .exe
//  override the built-in numbers at start-up; "bake" writes them into the source.
//
//  X(Name, value, min, max, phase)   phase: 0 = middlegame, 1 = endgame, 2 = both
//  (min / max are the limits the tuner stays inside.)
// ---------------------------------------------------------------------
#define WEIGHT_LIST \
    X(PawnMG,            82,   40,  250, 0) \
    X(PawnEG,            69,   40,  300, 1) \
    X(KnightMG,         458,  150,  700, 0) \
    X(KnightEG,         374,  150,  700, 1) \
    X(BishopMG,         514,  150,  700, 0) \
    X(BishopEG,         395,  150,  700, 1) \
    X(RookMG,           645,  250, 1000, 0) \
    X(RookEG,           654,  250, 1100, 1) \
    X(QueenMG,         1513,  500, 1800, 0) \
    X(QueenEG,         1073,  500, 1900, 1) \
    X(DoubledMG,        -14,  -80,   40, 0) \
    X(DoubledEG,         -6,  -80,   40, 1) \
    X(IsolatedMG,       -10,  -80,   40, 0) \
    X(IsolatedEG,       -16,  -80,   40, 1) \
    X(ConnectedMG,       10,  -40,   60, 0) \
    X(ConnectedEG,        8,  -40,   60, 1) \
    X(BishopPairMG,      32,  -20,  120, 0) \
    X(BishopPairEG,      66,  -20,  150, 1) \
    X(RookOpenMG,        40,  -30,  100, 0) \
    X(RookOpenEG,        -2,  -30,  100, 1) \
    X(RookSemiMG,        19,  -30,   80, 0) \
    X(RookSemiEG,        12,  -30,   80, 1) \
    X(RookSeventhMG,      1,  -30,   80, 0) \
    X(RookSeventhEG,     32,  -30,   80, 1) \
    X(KnightOutpostMG,   26,  -30,   80, 0) \
    X(KnightOutpostEG,    4,  -30,   80, 1) \
    X(BishopOutpostMG,   25,  -30,   80, 0) \
    X(BishopOutpostEG,    9,  -30,   80, 1) \
    X(ThreatPawnMG,      57,  -20,  120, 0) \
    X(ThreatPawnEG,      34,  -20,  120, 1) \
    X(ThreatMinorMG,     40,  -20,  100, 0) \
    X(ThreatMinorEG,     19,  -20,  100, 1) \
    X(ShieldMG,           6,  -20,   60, 0) \
    X(KingAttackMG,       0,  -10,   40, 0) \
    X(PasserKingDistEG,  14,  -10,   30, 1) \
    X(BackwardMG,          -5,  -40,   40, 0) \
    X(BackwardEG,         -14,  -40,   40, 1) \
    X(PasserSupportedEG,   16,  -20,   60, 1) \
    X(PasserFreeEG,        14,  -20,   80, 1) \
    X(PasserSafeEG,        10,  -20,   80, 1) \
    X(RookBehindPasserEG,   35,  -30,   80, 1) \
    X(BadBishopMG,         -5,  -20,   20, 0) \
    X(BadBishopEG,         -7,  -20,   20, 1) \
    X(MinorBehindPawnMG,   10,  -30,   60, 0) \
    X(MinorBehindPawnEG,    6,  -30,   60, 1) \
    X(KnightPawnAdj,        8,  -20,   20, 2) \
    X(RookPawnAdj,          6,  -20,   20, 2) \
    X(HangingMG,           10,  -30,  120, 0) \
    X(HangingEG,           13,  -30,  120, 1) \
    X(ThreatRookQueenMG,   59,  -30,  120, 0) \
    X(ThreatRookQueenEG,   14,  -30,  120, 1) \
    X(SafeCheckNMG,        58,  -20,  150, 0) \
    X(SafeCheckBMG,        15,  -20,  150, 0) \
    X(SafeCheckRMG,        63,  -20,  150, 0) \
    X(SafeCheckQMG,        31,  -20,  150, 0) \
    X(KingOpenFileMG,     -18,  -80,   30, 0) \
    X(StormNearMG,        -11,  -60,   30, 0) \
    X(StormFarMG,           0,  -60,   30, 0) \
    X(SpaceMG,              2,  -10,   20, 0) \
    X(KingAttackersMG,      2,  -20,   60, 0) \
    X(WeakKingSqMG,         9,  -20,   60, 0) \
    X(ThreatPushMG,        25,  -20,   80, 0) \
    X(ThreatPushEG,        11,  -20,   80, 1) \
    X(ThreatKingEG,        12,  -20,   80, 1) \
    X(UnstoppableEG,      128,  -50,  600, 1) \
    X(BishopPairPawnAdj,    5,  -20,   20, 2) \
    X(KnightPairAdj,       -6,  -40,   40, 2) \
    X(RookPairAdj,         -6,  -60,   40, 2) \
    X(QueenRookAdj,         3,  -60,   40, 2) \
    X(MinorsVsRookAdj,      0,  -80,   80, 2) \
    X(Tempo,             12,    0,   50, 2)

enum {
#define X(n, v, lo, hi, ph) W_##n,
    WEIGHT_LIST
#undef X
    NUM_W
};
struct WeightDef { const char *name; int def, lo, hi, ph; };
static const WeightDef WDEF[NUM_W] = {
#define X(n, v, lo, hi, ph) { #n, v, lo, hi, ph },
    WEIGHT_LIST
#undef X
};

// @TABLES-BEGIN  (the Texel tuner's "bake" rewrites everything up to @TABLES-END)
// Piece-square tables [king bucket][phase][piece P..K][square], square 0 = a1 seen
// from the side that owns the piece (Black's squares are mirrored). First row = rank 1.
// King bucket of a side: 0 = own king on files f-h, 1 = files a-c, 2 = files d-e.
static const int PSTV[3][2][6][64] = {
 { // king bucket 0: own king on the kingside
  {
   { // P MG
        0,    0,    0,    0,    0,    0,    0,    0,
      -19,  -25,  -29,  -21,  -22,   27,   29,  -10,
      -16,  -20,  -15,   -7,   -1,    3,   20,   -3,
      -13,  -16,    0,   12,   16,   14,    1,   -4,
       -3,    3,    6,   26,   34,   39,   12,   -2,
       10,   26,   38,   55,   57,   78,   40,   17,
       92,   90,   87,  103,  119,   74,   35,   18,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N MG
      -40,  -14,   17,   14,   18,    8,   -7,  -54,
      -14,   -2,    3,   24,   28,   25,   17,   -1,
      -14,   21,   18,   41,   46,   37,   37,    8,
       19,   37,   51,   61,   69,   72,   74,   51,
       30,   39,   56,   79,   66,   88,   59,   60,
       13,   45,   59,   76,  102,   98,   84,   69,
       -4,   16,   45,   94,   90,   89,   26,   32,
     -175,    0,  -19,   15,   82,  -75,    6,  -78,
   },
   { // B MG
       24,   31,   24,   14,   20,    8,   18,    9,
       24,   27,   28,   12,   20,   32,   41,   22,
       14,   31,   27,   26,   27,   37,   38,   26,
       23,   29,   37,   55,   55,   45,   34,   41,
       15,   35,   41,   60,   61,   60,   57,   17,
        1,   20,   31,   42,   62,   78,   51,   35,
      -13,   -7,    3,    0,   12,   17,   10,  -12,
      -23,  -33,  -46,  -15,  -16,  -87,   11,    1,
   },
   { // R MG
        7,   11,   15,   23,   28,   35,    4,  -20,
       -5,    0,    9,   20,   18,   25,   14,  -22,
       -7,    2,    3,   10,   15,   20,   21,   -1,
        1,   13,   17,   21,   25,   33,   40,   17,
       12,   29,   42,   45,   56,   67,   56,   34,
       19,   46,   54,   74,   83,  108,   87,   60,
       25,   28,   61,   81,   71,  103,   70,   55,
       47,   68,   80,   76,   74,   70,   78,   70,
   },
   { // Q MG
       35,   22,   27,   34,   31,   17,   15,   14,
       17,   23,   32,   31,   38,   38,   26,   13,
       14,   27,   20,   25,   27,   33,   35,   23,
       21,   15,   20,   17,   26,   35,   44,   31,
       11,   15,    4,    4,   22,   36,   40,   33,
        2,    8,    6,    5,   27,   38,   53,   38,
       -2,  -23,    5,   11,   -6,   38,   33,   47,
       11,   50,   67,   58,   77,  152,   91,   71,
   },
   { // K MG
        5,   62,   41,  -59,    5,  -41,    5,  -12,
       35,   29,  -22,  -62,  -61,  -34,   -6,  -15,
      -22,    7,  -32,  -50,  -48,  -46,  -16,  -53,
      -73,  -20,  -26,  -57,  -46,  -31,  -31,  -84,
      -86,  -35,  -76,  -87,  -71,  -52,  -53, -113,
     -176,  -94,  -93, -110,  -92,  -82,  -79, -163,
     -269, -168, -137,  -47,  -45,  -96, -110, -208,
     -146,  105,  136,  134,  229,  238,  147,  -76,
   },
  },
  {
   { // P EG
        0,    0,    0,    0,    0,    0,    0,    0,
       22,   26,   42,   38,   48,   34,   23,   26,
       20,   21,   26,   32,   35,   34,   19,   27,
       28,   30,   22,   19,   19,   24,   30,   30,
       38,   34,   27,   16,   19,   27,   43,   42,
       42,   38,   37,   27,   38,   47,   56,   40,
      -76,  -55,  -45,  -49,  -55,  -37,  -28,  -56,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N EG
      -28,  -12,  -23,   -1,   -1,   -7,   -2,   10,
      -16,    3,    2,   11,   10,   -3,    9,    4,
       -5,    3,   13,   27,   27,   10,    9,   11,
        6,   12,   30,   31,   34,   27,   13,   10,
        0,   10,   27,   28,   38,   22,   18,    3,
        1,   -3,   17,   19,   12,   15,   -4,   -9,
       -6,   10,   -1,    4,    4,  -11,    8,  -11,
       11,   -6,   -2,    4,    5,   37,  -14,  -38,
   },
   { // B EG
      -15,   -7,    2,    3,   -1,   14,   -4,   -4,
       -7,    0,    2,   14,   13,    5,    3,   -7,
        6,   16,   24,   26,   30,   20,   15,   10,
       -3,   12,   29,   28,   29,   26,   14,   -5,
        2,   17,   19,   27,   32,   17,   13,   12,
       13,   17,   23,   23,   20,   17,   24,    4,
       16,   26,   33,   26,   23,   31,   19,   10,
       30,   44,   30,   22,   25,   28,    8,    5,
   },
   { // R EG
       16,   10,   13,    7,    3,    3,   19,   26,
       21,   17,   19,   16,   14,    8,    5,   12,
       32,   31,   32,   26,   21,   25,   17,   14,
       46,   42,   40,   36,   32,   30,   29,   23,
       51,   52,   43,   35,   31,   34,   35,   31,
       64,   45,   42,   35,   29,   24,   29,   34,
       35,   29,   18,   11,   14,    1,   13,   15,
       62,   49,   40,   41,   46,   52,   49,   49,
   },
   { // Q EG
      -16,    7,  -11,  -12,  -21,  -26,  -61,  -12,
       18,   22,   15,   21,    7,  -16,  -29,  -25,
       36,   39,   56,   49,   47,   44,   33,   20,
       47,   76,   85,  106,   92,   72,   63,   60,
       71,   90,  116,  141,  134,  110,  101,   73,
       83,   98,  121,  141,  140,  121,  100,   84,
       95,  125,  128,  138,  140,  121,   90,   97,
       82,   66,   73,   91,   73,   11,   59,   62,
   },
   { // K EG
      -60,  -65,  -51,  -30,  -58,  -21,  -38,  -55,
      -44,  -26,   -4,    4,    5,    7,   -7,  -24,
      -13,   -1,   14,   21,   23,   27,   12,    4,
       12,   25,   27,   34,   33,   39,   33,   21,
       28,   43,   48,   46,   48,   54,   54,   36,
       46,   71,   59,   50,   48,   67,   76,   49,
       26,   86,   63,   27,   35,   70,   82,   21,
      -89,   25,   -2,   -3,  -16,   -3,   26, -106,
   },
  },
 },
 { // king bucket 1: own king on the queenside
  {
   { // P MG
        0,    0,    0,    0,    0,    0,    0,    0,
       11,   33,   23,  -20,  -31,  -24,  -34,  -39,
       14,   18,   -1,  -12,  -10,  -14,  -28,  -32,
       14,   -5,   12,    8,    9,   -3,  -19,  -32,
       16,   13,   17,   25,   18,   20,   -8,  -14,
       30,   44,   35,   49,   66,   72,   18,    3,
       95,  100,  130,  133,  120,  100,   70,   43,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N MG
      -44,  -31,   12,   12,    4,    1,  -20,  -31,
      -23,  -11,   10,   26,   20,    8,    2,  -28,
       -8,   20,   36,   44,   45,   13,   27,   -8,
       26,   49,   65,   67,   69,   61,   64,   34,
       38,   50,   75,   86,   67,   71,   46,   51,
        2,   62,   65,  100,   93,   76,   65,   42,
      -19,    8,   65,   84,   99,   71,   18,   23,
     -143,    0,    2,   50,   96,  -59,   18,  -62,
   },
   { // B MG
        2,  -13,   21,    9,    2,   13,    5,   -5,
       22,   45,   40,   16,   15,    5,   13,    9,
       22,   42,   40,   35,   20,   22,   23,   14,
       25,   30,   47,   60,   52,   33,   35,   28,
        5,   43,   50,   59,   53,   52,   46,   31,
       -5,   26,   38,   50,   52,   74,   41,   26,
      -43,  -32,   -4,   23,    0,    7,    5,    8,
      -24,   -6,  -41,  -24,   23,  -72,  -49,  -25,
   },
   { // R MG
      -48,  -32,   11,   22,   15,   21,   13,    5,
      -41,  -15,    0,    0,   10,    8,    6,  -12,
      -36,   -5,   -3,  -10,   -3,   -1,    8,   -2,
       -8,    2,    7,    4,   17,   16,   23,   -3,
        8,   47,   47,   41,   45,   54,   49,   17,
       31,   56,   54,   59,   91,   80,   68,   35,
       31,   62,   68,   75,   81,   85,   59,   22,
       78,   78,   86,   50,   58,   86,   68,   45,
   },
   { // Q MG
      -12,  -26,   16,   15,   18,   19,   17,   42,
      -28,    3,   34,   24,   18,   19,   25,   28,
      -15,   18,   18,   16,   14,   10,   20,   20,
       13,  -10,   13,   14,   20,   13,   31,   13,
        2,   12,   15,   -5,    0,   19,   16,   22,
       -8,   14,    3,   -1,   15,   15,   30,   30,
        0,  -28,   35,   15,   27,   22,   11,   51,
       22,   67,  156,  139,   87,  186,   63,   58,
   },
   { // K MG
       21,   54,   35,  -59,    5,  -20,   42,   18,
       49,   53,   28,  -62,  -61,  -23,   12,   15,
       19,   50,   18,  -50,  -48,  -39,   -2,  -40,
      -23,   34,   33,  -57,  -46,  -28,  -27,  -79,
      -25,   25,   -8,  -87,  -71,  -55,  -48, -108,
     -111,  -23,  -22, -110,  -92,  -81,  -75, -160,
     -207, -105,  -71,  -47,  -45,  -85,  -97, -190,
     -107,  121,  164,  134,  229,  251,  164,  -55,
   },
  },
  {
   { // P EG
        0,    0,    0,    0,    0,    0,    0,    0,
       28,   25,   37,   41,   42,   39,   30,   27,
       31,   30,   36,   34,   32,   27,   24,   25,
       38,   44,   31,   25,   19,   25,   26,   30,
       44,   49,   41,   26,   24,   23,   40,   39,
       37,   54,   64,   40,   25,   25,   40,   43,
      -84,  -42,  -28,  -69,  -61,  -74,  -51,  -61,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N EG
      -11,    3,   -8,   -1,  -11,  -24,   -7,  -38,
       11,   19,   -2,    6,    5,   -4,   -7,    2,
        6,    3,    1,   20,   19,   12,   -3,  -11,
        9,    6,   19,   23,   20,   20,    0,    2,
        5,    7,   18,   19,   29,   17,    7,   -7,
        2,   -1,   12,    6,    3,    8,  -13,  -16,
       -5,    4,   -6,    4,   -6,  -19,   -1,  -13,
      -12,  -31,    5,  -13,  -19,   -1,  -31,  -36,
   },
   { // B EG
      -14,    4,    4,    4,    2,    4,   -8,   -6,
        3,   -2,    1,   12,    8,    2,    0,    3,
       10,    8,   13,   17,   26,   12,   11,    3,
        3,   12,   19,   19,   20,   24,   -1,   -6,
        4,   10,   14,   25,   26,   14,   12,   -3,
       13,   23,   23,   22,   20,    9,    9,   -7,
        5,   28,   28,   14,   26,   33,   17,    6,
       11,   16,    2,   15,    9,   27,   69,   23,
   },
   { // R EG
       27,   20,    3,   -1,   -1,   -6,   -3,    5,
       13,   17,   13,   10,    7,    5,   -4,    6,
       22,   15,   28,   18,   18,   17,    4,   12,
       28,   32,   33,   31,   27,   23,   20,   26,
       28,   31,   32,   23,   23,   22,   25,   33,
       33,   26,   32,   26,   10,   14,   19,   36,
        7,    2,    3,   -6,   -8,  -13,   -4,   16,
       25,   31,   37,   38,   31,   22,   25,   46,
   },
   { // Q EG
      -86,  -65,  -65,  -40,  -38,  -55,  -41,  -63,
      -56,  -65,  -48,  -11,   -8,  -14,  -25,  -23,
       -3,    1,   24,   17,   26,   21,    2,    4,
        1,   56,   49,   67,   61,   56,   23,   26,
       24,   44,   65,  117,  121,   76,   63,   34,
       53,   45,   81,  103,   93,   81,   51,   12,
       39,   67,   43,   86,   55,   75,   44,   10,
       24,    0,  -50,   -6,    1,  -47,   10,   22,
   },
   { // K EG
      -46,  -46,  -33,  -30,  -58,  -34,  -61,  -78,
      -34,  -19,   -7,    4,    5,   -3,  -21,  -42,
       -9,    1,   14,   21,   23,   17,    0,   -8,
       13,   23,   26,   34,   33,   32,   25,   11,
       26,   41,   45,   46,   48,   49,   48,   28,
       44,   65,   54,   50,   48,   63,   72,   42,
       23,   79,   58,   27,   35,   68,   83,   17,
      -84,   24,   -3,   -3,  -16,    0,   29, -109,
   },
  },
 },
 { // king bucket 2: own king on the centre
  {
   { // P MG
        0,    0,    0,    0,    0,    0,    0,    0,
      -15,   -8,  -13,  -22,  -18,    4,    8,  -18,
       -4,  -10,    6,  -17,   -6,   -7,   11,  -15,
      -13,  -14,   13,   15,   17,   10,   -9,  -15,
       -7,    8,   13,   29,   30,   21,   14,   -7,
       11,   16,   10,   25,    8,   29,   21,    7,
       58,   53,   32,   32,   13,   27,   24,    4,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N MG
      -54,   -9,  -12,  -11,    6,  -21,  -12,  -39,
      -11,   -2,    8,   24,   27,   22,   13,   -4,
      -16,   22,   22,   31,   34,   29,   35,   -7,
       14,   18,   47,   47,   55,   56,   45,   33,
       21,   39,   31,   58,   48,   51,   40,   48,
      -12,   54,   22,   72,   89,   67,   65,   34,
      -28,  -44,   20,   33,   21,   50,  -21,   -5,
     -195,  -68, -138,  -85,   70, -285,  -50, -125,
   },
   { // B MG
        0,   16,    7,  -11,   18,   -8,   -9,   -6,
       31,   37,   20,   19,   20,   23,   31,   21,
       10,   30,   32,   16,   16,   29,   30,    0,
       27,    8,   28,   38,   35,   32,    6,   35,
       16,   34,   18,   37,   40,   37,   42,   14,
       -9,   14,   20,   43,   48,   48,   37,   19,
      -39,  -18,  -16,  -34,  -17,   -3,   -7,  -34,
      -42,  -57, -104,  -91,  -10, -195,  -65,   -9,
   },
   { // R MG
       -1,   -1,   -2,    1,   16,   -2,   -3,   13,
      -19,  -11,  -13,   -5,    6,  -10,   -3,  -33,
      -24,  -19,  -28,  -17,  -12,  -23,   -6,   -9,
      -16,  -29,    4,  -12,    0,    2,    2,   -4,
       -8,    2,   17,   -5,   14,   21,   18,    9,
       11,   33,   21,   45,   62,   52,   38,   20,
       12,   -3,   39,   67,   64,   77,   -3,   16,
       57,   80,   54,   62,   78,   67,   72,   49,
   },
   { // Q MG
       24,    3,   13,   21,   12,    1,    6,   29,
        9,   17,   28,   24,   29,   28,   34,   16,
       -9,   12,    8,   13,   10,   16,   14,   -3,
        6,  -12,   -1,    1,    7,    4,    6,   -2,
      -16,   -9,  -30,  -12,   -4,   -3,    0,   20,
      -25,  -13,  -17,   -1,    9,   -1,   18,   11,
      -46,  -50,  -24,  -32,  -43,    6,  -19,    6,
      -43,   25,   49,   70,   62,   88,   -4,    0,
   },
   { // K MG
        5,   62,   41,  -38,   25,  -20,   42,   18,
       35,   29,  -22,  -44,  -43,  -23,   12,   15,
      -22,    7,  -32,  -51,  -49,  -39,   -2,  -40,
      -73,  -20,  -26,  -66,  -54,  -28,  -27,  -79,
      -86,  -35,  -76,  -91,  -77,  -55,  -48, -108,
     -176,  -94,  -93, -110, -102,  -81,  -75, -160,
     -269, -168, -137,  -39,  -39,  -85,  -97, -190,
     -146,  105,  136,  143,  252,  251,  164,  -55,
   },
  },
  {
   { // P EG
        0,    0,    0,    0,    0,    0,    0,    0,
       31,   31,   50,   54,   46,   40,   23,   30,
       28,   32,   31,   43,   42,   40,   22,   30,
       39,   41,   28,   26,   22,   31,   34,   34,
       44,   41,   38,   25,   26,   35,   38,   42,
       38,   42,   51,   49,   55,   49,   40,   40,
      -78,  -65,  -36,  -32,  -19,  -51,  -48,  -58,
        0,    0,    0,    0,    0,    0,    0,    0,
   },
   { // N EG
      -43,   -7,    3,   26,   19,   12,   -7,  -38,
      -14,   22,   17,   16,   17,    9,   15,   -5,
       10,   18,   20,   40,   37,   13,   20,    6,
       26,   33,   44,   50,   43,   43,   31,   21,
       24,   23,   49,   43,   51,   42,   29,   16,
       20,   10,   40,   33,   27,   29,   10,    6,
       10,   35,   16,   35,   42,    8,   29,   11,
        4,   18,   47,   37,    5,   76,   25,  -17,
   },
   { // B EG
        8,    9,    7,   21,   12,   12,   17,    9,
        4,    7,   16,   18,   16,    9,    8,    6,
       18,   26,   31,   34,   41,   27,   22,   27,
       12,   30,   39,   40,   41,   35,   32,   12,
       15,   30,   38,   40,   39,   31,   27,   19,
       28,   32,   38,   29,   25,   34,   31,   17,
       27,   35,   38,   37,   32,   40,   31,   21,
       35,   39,   38,   38,   29,   62,   32,    9,
   },
   { // R EG
       20,   21,   26,   20,   15,   25,   25,    9,
       21,   31,   36,   31,   28,   32,   22,   27,
       49,   43,   50,   48,   48,   53,   34,   38,
       59,   67,   56,   60,   58,   56,   55,   48,
       67,   70,   63,   66,   64,   58,   59,   56,
       70,   58,   63,   59,   49,   55,   54,   63,
       42,   48,   38,   26,   25,   19,   41,   39,
       61,   53,   61,   58,   53,   57,   53,   64,
   },
   { // Q EG
      -91,  -68, -115,  -97,  -75,  -85,  -58,  -57,
      -32,  -66,  -92,  -67,  -82,  -76,  -68,  -33,
       18,  -13,   20,   -8,   24,   28,   25,   54,
       -3,   53,   71,   92,   89,   82,   83,   65,
       59,   81,  133,  135,  146,  135,  111,   63,
       41,   94,  120,  113,  123,  127,   94,   54,
       97,   99,  126,  118,  132,   98,  110,   73,
       94,   68,   32,   30,   45,   26,   85,   80,
   },
   { // K EG
      -60,  -65,  -51,  -58,  -86,  -34,  -61,  -78,
      -44,  -26,   -4,  -23,  -22,   -3,  -21,  -42,
      -13,   -1,   14,    0,    2,   17,    0,   -8,
       12,   25,   27,   18,   16,   32,   25,   11,
       28,   43,   48,   31,   33,   49,   48,   28,
       46,   71,   59,   38,   39,   63,   72,   42,
       26,   86,   63,   16,   25,   68,   83,   17,
      -89,   25,   -2,  -13,  -32,    0,   29, -109,
   },
  },
 },
};
// Passed-pawn bonus [phase][rank seen from the pawn's side, 0..7].
static const int PASSEDV[2][8] = {
  {0, -3, -8, -7, 17, 45, 76, 0},
  {0, 18, 19, 8, 12, 42, 189, 0},
};
// Mobility [phase][piece N,B,R,Q][number of safe squares 0..27].
static const int MOBV[2][4][28] = {
 {
  {-40, -23, -14, -7, 0, 6, 12, 18, 29, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184},  // N MG
  {-49, -37, -23, -14, -7, -2, 2, 1, 4, 6, 12, 9, 15, -4, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168},  // B MG
  {-54, -38, -30, -20, -16, -10, -5, 1, 6, 11, 17, 22, 26, 41, 75, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114, 120},  // R MG
  {-50, -48, -43, -41, -39, -37, -34, -31, -29, -28, -27, -27, -26, -27, -24, -26, -20, -14, -2, 12, 43, 191, 143, 553, 342, 600, 392, 600},  // Q MG
 },
 {
  {-88, -35, -10, 3, 14, 22, 22, 19, 9, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69},  // N EG
  {-54, -27, -20, -8, 0, 8, 11, 13, 14, 14, 9, 11, 10, 12, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105},  // B EG
  {-61, -44, -30, -14, -3, 4, 8, 11, 17, 19, 20, 22, 23, 14, -1, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80},  // R EG
  {-73, -54, -64, -36, -11, 5, 18, 26, 36, 42, 51, 56, 64, 66, 67, 70, 63, 50, 32, 15, -15, -163, -104, -409, -257, -482, -315, -530},  // Q EG
 },
};
// King danger [attack units 0..63] (middlegame; attacker needs 2+ pieces on the king zone and a queen).
static const int KINGDANGERV[64] = {
  0, 1, 6, 13, 24, 40, 38, 18, 34, 30, 80, 54, 44, 57, 59, 112, 57, 69, 82, 87, 161, 118, 131, 132, 125, 224, 160, 195, 167, 177, 247, 242, 267, 297, 243, 391, 414, 452, 221, 498, 494, 543, 497, 225, 500, 503, 477, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500
};
// @TABLES-END

// Parameter layout:  [weights | PST 2x6x64 | passed 2x8 | mobility 2x4x28 | king danger 64]
enum { PST_BASE = NUM_W, PAS_BASE = PST_BASE + 3 * 2 * 6 * 64, MOB_BASE = PAS_BASE + 16,
       KD_BASE = MOB_BASE + 2 * 4 * 28, NUM_PARAMS = KD_BASE + 64 };
static int TP[NUM_PARAMS];
const int KBUCKETS = 3;
static inline int PSTI(int kb, int ph, int t, int sq) { return PST_BASE + ((kb * 2 + ph) * 6 + t) * 64 + sq; }
static const int KB_OF_FILE[8] = {1, 1, 1, 2, 2, 0, 0, 0};
static inline int PASI(int ph, int r) { return PAS_BASE + ph * 8 + r; }
static inline int MOBI(int ph, int i, int cnt) { return MOB_BASE + (ph * 4 + i) * 28 + cnt; }
static inline int KDI(int u) { return KD_BASE + u; }
static inline int param_lo(int i) { return i < NUM_W ? WDEF[i].lo : i >= KD_BASE ? -100 : -600; }
static inline int param_hi(int i) { return i < NUM_W ? WDEF[i].hi : i >= KD_BASE ? 1200 : 600; }

static void params_reset() {
    for (int i = 0; i < NUM_W; i++) TP[i] = WDEF[i].def;
    for (int kb = 0; kb < KBUCKETS; kb++)
        for (int ph = 0; ph < 2; ph++)
            for (int t = 0; t < 6; t++)
                for (int s = 0; s < 64; s++) TP[PSTI(kb, ph, t, s)] = PSTV[kb][ph][t][s];
    for (int ph = 0; ph < 2; ph++) for (int r = 0; r < 8; r++) TP[PASI(ph, r)] = PASSEDV[ph][r];
    for (int ph = 0; ph < 2; ph++) for (int i = 0; i < 4; i++) for (int c = 0; c < 28; c++) TP[MOBI(ph, i, c)] = MOBV[ph][i][c];
    for (int u = 0; u < 64; u++) TP[KDI(u)] = KINGDANGERV[u];
}

// fixed (not tuned) shape constants
static const int phaseInc[6] = {0, 1, 1, 2, 4, 0};
static const int KATT_W[6] = {0, 2, 2, 3, 5, 0};

// Trace: the eval written as  base + sum(param * coef), White's point of view,
// tapered and scaled. The tuner and the "trace" command use it.
struct TraceRaw { int16_t idx; int8_t ph; int8_t color; float mult; };
struct TraceE { int idx; float coef; };
struct Trace {
    TraceRaw raw[1024]; int nraw;
    TraceE e[1024]; int n;
    double baseMg;          // non-linear middlegame part (none left in 0.3), White's view
    double base;            // final constant part
    bool skip;              // special endgame eval: not linear, the tuner skips it
};

static inline int distance(int a, int b) { return max(abs((a >> 3) - (b >> 3)), abs((a & 7) - (b & 7))); }

// Endgame knowledge from CLPext 0.5, applied to a White's-view score:
// scale factor out of 64 (drawish endings), then mop-up vs a bare king and
// the KBN corner drive. Used by the handcrafted eval and on top of the net.
static int egLayer(const Pos &p, int score, int &sf, bool &special) {
    const U64 DARK = 0xAA55AA55AA55AA55ULL;
    int ksq[2] = {lsb(p.bb[KING]), lsb(p.bb[6 + KING])};
    int strong = score > 0 ? WHITE : BLACK, weakSide = strong ^ 1;
    int npm[2];
    for (int c = 0; c < 2; c++)
        npm[c] = 320 * popcnt(p.bb[c * 6 + KNIGHT]) + 330 * popcnt(p.bb[c * 6 + BISHOP]) + 500 * popcnt(p.bb[c * 6 + ROOK]) + 950 * popcnt(p.bb[c * 6 + QUEEN]);
    U64 sP = p.bb[strong * 6 + PAWN], wP = p.bb[weakSide * 6 + PAWN];
    sf = 64; special = false;
    if (!sP && npm[strong] - npm[weakSide] <= 330) sf = 8;                      // no pawns, not enough extra material
    bool ocb = popcnt(p.bb[BISHOP]) == 1 && popcnt(p.bb[6 + BISHOP]) == 1 &&
               (bool)(p.bb[BISHOP] & DARK) != (bool)(p.bb[6 + BISHOP] & DARK);
    if (ocb) {
        bool onlyBishops = !(p.bb[KNIGHT] | p.bb[6 + KNIGHT] | p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN]);
        if (onlyBishops) sf = sf * 32 / 64;                                     // pure opposite bishops
        else if (npm[0] == npm[1]) sf = min(sf, 46);                            // opposite bishops with more pieces
    }
    bool rooksOnly = popcnt(p.bb[ROOK]) == 1 && popcnt(p.bb[6 + ROOK]) == 1 &&
                     !(p.bb[KNIGHT] | p.bb[6 + KNIGHT] | p.bb[BISHOP] | p.bb[6 + BISHOP] | p.bb[QUEEN] | p.bb[6 + QUEEN]);
    const U64 QSIDE = FILE_A | (FILE_A << 1) | (FILE_A << 2) | (FILE_A << 3);
    if (rooksOnly && sP && popcnt(sP) - popcnt(wP) <= 1 && (!(sP & QSIDE) || !(sP & ~QSIDE)))
        sf = min(sf, 44);                                                       // rook ending, all pawns on one wing
    if (rooksOnly && popcnt(sP) == 1 && !wP && (forwardFile[strong][lsb(sP)] & BIT(ksq[weakSide])))
        sf = min(sf, 16);                                                       // KRP vs KR, defending king in front
    if (!npm[strong] && !npm[weakSide] && !wP && sP && ((sP & ~FILE_A) == 0 || (sP & ~FILE_H) == 0)) {
        int qsq = (lsb(sP) & 7) + (strong == WHITE ? 56 : 0);                   // rook pawn(s) vs bare king in the corner
        if (distance(ksq[weakSide], qsq) <= 1) sf = 0;
    }
    score = score * sf / 64;
    // bare enemy king: drive it to the edge (KBN: to a corner of the bishop's colour)
    if (!wP && !npm[weakSide] && score != 0) {
        bool kbn = !sP && npm[strong] == 650 && p.bb[strong * 6 + KNIGHT] && p.bb[strong * 6 + BISHOP];
        if (npm[strong] >= 500 || kbn) {
            int wk = ksq[weakSide], sk = ksq[strong];
            int f = wk & 7, r = wk >> 3;
            int edge = max(3 - f, f - 4) + max(3 - r, r - 4);                    // 0 centre .. 6 corner
            int bonus = 20 * edge + 10 * (7 - distance(wk, sk));
            if (kbn) {
                bool darkB = p.bb[strong * 6 + BISHOP] & DARK;
                int c1 = darkB ? 0 : 7, c2 = darkB ? 63 : 56;
                bonus = 300 + 60 * (7 - min(distance(wk, c1), distance(wk, c2))) + 10 * (7 - distance(wk, sk));
            }
            score += strong == WHITE ? bonus : -bonus;
            special = true;
        }
    }
    return score;
}

// Pawn hash: the pawn-only part of the eval (material, PST, structure, passer
// tables) cached per pawn structure. Only used by the search, never by the tuner.
struct PawnEntry { U64 key; int mg, eg; U64 passers[2]; };
const int PAWN_HASH = 16384;

static inline U64 pawnAttacksBB(U64 b, int c) {
    return c == WHITE ? (((b & ~FILE_A) << 7) | ((b & ~FILE_H) << 9)) : (((b & ~FILE_A) >> 9) | ((b & ~FILE_H) >> 7));
}

// Returns the score from White's point of view, without tempo.
template <bool TR>
static int evalCore(const Pos &p, Trace *tr, PawnEntry *ptab) {
    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0;
    auto ADD = [&](int c, int idx, int mult, int ph) {
        if (ph == 0) mg[c] += TP[idx] * mult; else eg[c] += TP[idx] * mult;
        if (TR) tr->raw[tr->nraw++] = {(int16_t)idx, (int8_t)ph, (int8_t)c, (float)mult};
    };
    auto ADD2 = [&](int c, int idx, int mult) {            // one weight used in both phases
        ADD(c, idx, mult, 0); ADD(c, idx, mult, 1);
    };
    auto ADDF = [&](int c, int idx, float traceMult, int value, int ph) {   // value already computed in ints
        if (ph == 0) mg[c] += value; else eg[c] += value;
        if (TR) tr->raw[tr->nraw++] = {(int16_t)idx, (int8_t)ph, (int8_t)c, traceMult};
    };
    if (TR) { tr->nraw = 0; tr->baseMg = 0; tr->skip = false; }

    U64 pawnAttBB[2] = {pawnAttacksBB(p.bb[PAWN], WHITE), pawnAttacksBB(p.bb[6 + PAWN], BLACK)};
    int ksq[2] = {kingSq(p, 0), kingSq(p, 1)};
    int kb[2] = {KB_OF_FILE[ksq[0] & 7], KB_OF_FILE[ksq[1] & 7]};
    U64 kzone[2] = {kingAtt[ksq[0]] | BIT(ksq[0]), kingAtt[ksq[1]] | BIT(ksq[1])};
    int attUnits[2] = {0, 0}, attCnt[2] = {0, 0};
    U64 attBy[2][6] = {{0}};                               // attacks per piece type
    U64 attNK[2] = {pawnAttBB[0], pawnAttBB[1]};           // all attacks except the king's
    U64 passers[2] = {0, 0};
    const U64 DARK = 0xAA55AA55AA55AA55ULL;

    // ---- pawn structure (pawn hash in the search, computed fresh for the tuner)
    U64 pkey = p.pawnKey ^ (0x9E3779B97F4A7C15ULL * (U64)(1 + kb[0] + 3 * kb[1]));
    PawnEntry *pe = (!TR && ptab) ? &ptab[pkey & (PAWN_HASH - 1)] : nullptr;
    if (pe && pe->key == pkey) {
        mg[0] += pe->mg; eg[0] += pe->eg;
        passers[0] = pe->passers[0]; passers[1] = pe->passers[1];
    } else {
        for (int c = 0; c < 2; c++) {
            int them = c ^ 1;
            U64 ownP = p.bb[c * 6 + PAWN], oppP = p.bb[them * 6 + PAWN];
            U64 b = ownP;
            int up = c == WHITE ? 8 : -8;
            while (b) {
                int s = poplsb(b);
                int rel = c == WHITE ? s : (s ^ 56);
                int rr = rel >> 3;
                ADD(c, W_PawnMG, 1, 0); ADD(c, W_PawnEG, 1, 1);
                ADD(c, PSTI(kb[c], 0, PAWN, rel), 1, 0);
                ADD(c, PSTI(kb[c], 1, PAWN, rel), 1, 1);
                if (!(passedMask[c][s] & oppP)) {
                    passers[c] |= BIT(s);
                    ADD(c, PASI(0, rr), 1, 0);
                    ADD(c, PASI(1, rr), 1, 1);
                    if (rr >= 3 && (pawnAttBB[c] & BIT(s))) ADD(c, W_PasserSupportedEG, rr - 2, 1);
                }
                if (!(adjFiles[s] & ownP)) { ADD(c, W_IsolatedMG, 1, 0); ADD(c, W_IsolatedEG, 1, 1); }
                else if (!(adjFiles[s] & ownP & ~passedMask[c][s]) && (pawnAttBB[them] & BIT(s + up))) {
                    ADD(c, W_BackwardMG, 1, 0); ADD(c, W_BackwardEG, 1, 1);
                }
                if (forwardFile[c][s] & ownP) { ADD(c, W_DoubledMG, 1, 0); ADD(c, W_DoubledEG, 1, 1); }
                U64 phalanx = adjFiles[s] & (RANK_1 << (8 * (s >> 3))) & ownP;
                if ((pawnAttBB[c] & BIT(s)) || phalanx) { ADD(c, W_ConnectedMG, 1, 0); ADD(c, W_ConnectedEG, 1, 1); }
            }
        }
        if (pe) {
            pe->key = pkey; pe->mg = mg[0] - mg[1]; pe->eg = eg[0] - eg[1];
            pe->passers[0] = passers[0]; pe->passers[1] = passers[1];
        }
    }

    // ---- pieces
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        U64 ownP = p.bb[c * 6 + PAWN], oppP = p.bb[them * 6 + PAWN];
        U64 mobArea = ~(p.occ[c]) & ~pawnAttBB[them];
        int nOwnPawns = popcnt(ownP);
        for (int pt = KNIGHT; pt <= KING; pt++) {
            U64 b = p.bb[c * 6 + pt];
            phase += phaseInc[pt] * popcnt(b);
            while (b) {
                int s = poplsb(b);
                int rel = c == WHITE ? s : (s ^ 56);
                int rr = rel >> 3;
                int up = c == WHITE ? 8 : -8;
                if (pt != KING) { ADD(c, W_PawnMG + 2 * pt, 1, 0); ADD(c, W_PawnEG + 2 * pt, 1, 1); }
                ADD(c, PSTI(kb[c], 0, pt, rel), 1, 0);
                ADD(c, PSTI(kb[c], 1, pt, rel), 1, 1);
                if (pt == KING) continue;
                U64 a;
                if (pt == KNIGHT) a = knightAtt[s];
                else if (pt == BISHOP) a = bishopAttacks(s, p.all ^ p.bb[c * 6 + QUEEN]);
                else if (pt == ROOK) a = rookAttacks(s, p.all ^ p.bb[c * 6 + QUEEN] ^ p.bb[c * 6 + ROOK]);
                else a = queenAttacks(s, p.all);
                attBy[c][pt] |= a; attNK[c] |= a;
                int cnt = popcnt(a & mobArea);
                ADD(c, MOBI(0, pt - 1, cnt), 1, 0);
                ADD(c, MOBI(1, pt - 1, cnt), 1, 1);
                U64 ka = a & kzone[them];
                if (ka) { attCnt[c]++; attUnits[c] += KATT_W[pt] * popcnt(ka); }
                if (pt == KNIGHT || pt == BISHOP) {
                    if (rr >= 3 && rr <= 5 && (pawnAttBB[c] & BIT(s)) && !(passedMask[c][s] & adjFiles[s] & oppP)) {
                        int w = pt == KNIGHT ? W_KnightOutpostMG : W_BishopOutpostMG;
                        ADD(c, w, 1, 0); ADD(c, w + 1, 1, 1);
                    }
                    if (rr < 7 && (ownP & BIT(s + up))) { ADD(c, W_MinorBehindPawnMG, 1, 0); ADD(c, W_MinorBehindPawnEG, 1, 1); }
                    if (pt == KNIGHT) ADD2(c, W_KnightPawnAdj, nOwnPawns - 5);
                    else {
                        int same = popcnt(ownP & ((DARK & BIT(s)) ? DARK : ~DARK));
                        if (same) { ADD(c, W_BadBishopMG, same, 0); ADD(c, W_BadBishopEG, same, 1); }
                    }
                }
                if (pt == ROOK) {
                    if (!(fileMask[s] & ownP)) {
                        if (!(fileMask[s] & oppP)) { ADD(c, W_RookOpenMG, 1, 0); ADD(c, W_RookOpenEG, 1, 1); }
                        else { ADD(c, W_RookSemiMG, 1, 0); ADD(c, W_RookSemiEG, 1, 1); }
                    }
                    if (rr == 6) { ADD(c, W_RookSeventhMG, 1, 0); ADD(c, W_RookSeventhEG, 1, 1); }
                    ADD2(c, W_RookPawnAdj, nOwnPawns - 5);
                }
            }
        }
        if (popcnt(p.bb[c * 6 + BISHOP]) >= 2) { ADD(c, W_BishopPairMG, 1, 0); ADD(c, W_BishopPairEG, 1, 1); }
        {   // material imbalance
            int nN = popcnt(p.bb[c * 6 + KNIGHT]), nB = popcnt(p.bb[c * 6 + BISHOP]), nR = popcnt(p.bb[c * 6 + ROOK]);
            int nQ = popcnt(p.bb[c * 6 + QUEEN]), nP = popcnt(ownP);
            int eMin = popcnt(p.bb[them * 6 + KNIGHT] | p.bb[them * 6 + BISHOP]), eR = popcnt(p.bb[them * 6 + ROOK]);
            if (nB >= 2 && nP != 5) ADD2(c, W_BishopPairPawnAdj, nP - 5);
            if (nN >= 2) ADD2(c, W_KnightPairAdj, 1);
            if (nR >= 2) ADD2(c, W_RookPairAdj, 1);
            if (nQ && nR) ADD2(c, W_QueenRookAdj, 1);
            if (nN + nB - eMin >= 2 && eR - nR >= 1) ADD2(c, W_MinorsVsRookAdj, 1);
        }
        int k = ksq[c], kr = c == WHITE ? (k >> 3) : 7 - (k >> 3);
        if (kr <= 1) {
            U64 shield = (fileMask[k] | adjFiles[k]) & passedMask[c][k];
            U64 near = c == WHITE ? (shield & (0xFFFFULL << (8 * ((k >> 3) + 1)))) : (shield & (0xFFFFULL << (8 * max(0, (k >> 3) - 2))));
            int n = popcnt(near & ownP);
            if (n) ADD(c, W_ShieldMG, n, 0);
        }
    }
    U64 attAll[2] = {attNK[0] | kingAtt[ksq[0]], attNK[1] | kingAtt[ksq[1]]};

    // ---- threats, king safety, passed pawns (need both sides' attack maps)
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1;
        U64 ownP = p.bb[c * 6 + PAWN], oppP = p.bb[them * 6 + PAWN];
        U64 enemyPieces = p.bb[them * 6 + KNIGHT] | p.bb[them * 6 + BISHOP] | p.bb[them * 6 + ROOK] | p.bb[them * 6 + QUEEN];
        int tp = popcnt(pawnAttBB[c] & enemyPieces);
        if (tp) { ADD(c, W_ThreatPawnMG, tp, 0); ADD(c, W_ThreatPawnEG, tp, 1); }
        int tm = popcnt((attBy[c][KNIGHT] | attBy[c][BISHOP]) & (p.bb[them * 6 + ROOK] | p.bb[them * 6 + QUEEN]));
        if (tm) { ADD(c, W_ThreatMinorMG, tm, 0); ADD(c, W_ThreatMinorEG, tm, 1); }
        int trq = popcnt(attBy[c][ROOK] & p.bb[them * 6 + QUEEN]);
        if (trq) { ADD(c, W_ThreatRookQueenMG, trq, 0); ADD(c, W_ThreatRookQueenEG, trq, 1); }
        int hang = popcnt(attAll[c] & ~attAll[them] & enemyPieces);
        if (hang) { ADD(c, W_HangingMG, hang, 0); ADD(c, W_HangingEG, hang, 1); }
        // threat by a safe pawn push
        U64 push = (c == WHITE ? (ownP << 8) : (ownP >> 8)) & ~p.all;
        U64 push2 = (c == WHITE ? ((push & (RANK_1 << 16)) << 8) : ((push & (RANK_1 << 40)) >> 8)) & ~p.all;
        U64 safePush = (push | push2) & ~pawnAttBB[them] & (attAll[c] | ~attAll[them]);
        int tpp = popcnt(pawnAttacksBB(safePush, c) & enemyPieces);
        if (tpp) { ADD(c, W_ThreatPushMG, tpp, 0); ADD(c, W_ThreatPushEG, tpp, 1); }
        // king attacks an undefended piece
        int tk = popcnt(kingAtt[ksq[c]] & enemyPieces & ~attAll[them]);
        if (tk) ADD(c, W_ThreatKingEG, tk, 1);
        // attack on the enemy king
        if (attCnt[c]) {
            ADD(c, W_KingAttackMG, attUnits[c], 0);
            ADD(c, W_KingAttackersMG, attCnt[c], 0);
        }
        if (attCnt[c] >= 2 && p.bb[c * 6 + QUEEN]) ADD(c, KDI(min(attUnits[c], 63)), 1, 0);   // king danger table
        int weak = popcnt(kzone[them] & attAll[c] & ~attNK[them]);
        if (weak) ADD(c, W_WeakKingSqMG, weak, 0);
        // safe checks against the enemy king
        int ek = ksq[them];
        U64 safe = ~p.occ[c] & ~attAll[them];
        int sc;
        if ((sc = popcnt(knightAtt[ek] & attBy[c][KNIGHT] & safe))) ADD(c, W_SafeCheckNMG, sc, 0);
        U64 bchk = bishopAttacks(ek, p.all), rchk = rookAttacks(ek, p.all);
        if ((sc = popcnt(bchk & attBy[c][BISHOP] & safe))) ADD(c, W_SafeCheckBMG, sc, 0);
        if ((sc = popcnt(rchk & attBy[c][ROOK] & safe))) ADD(c, W_SafeCheckRMG, sc, 0);
        if ((sc = popcnt((bchk | rchk) & attBy[c][QUEEN] & safe))) ADD(c, W_SafeCheckQMG, sc, 0);
        // own king: open files and enemy pawn storm
        int k = ksq[c], kf = k & 7, krel = c == WHITE ? (k >> 3) : 7 - (k >> 3);
        int openF = 0, stormNear = 0, stormFar = 0;
        for (int f = max(0, kf - 1); f <= min(7, kf + 1); f++) {
            U64 fm = FILE_A << f;
            if (!(fm & ownP)) openF++;
            U64 ep = fm & oppP;
            while (ep) {
                int es = poplsb(ep);
                int erel = c == WHITE ? (es >> 3) : 7 - (es >> 3);
                int d = erel - krel;
                if (d >= 1 && d <= 2) stormNear++;
                else if (d >= 3 && d <= 4) stormFar++;
            }
        }
        if (openF) ADD(c, W_KingOpenFileMG, openF, 0);
        if (stormNear) ADD(c, W_StormNearMG, stormNear, 0);
        if (stormFar) ADD(c, W_StormFarMG, stormFar, 0);
        // space: safe central squares on our side of the board
        const U64 CENTER_FILES = (FILE_A << 2) | (FILE_A << 3) | (FILE_A << 4) | (FILE_A << 5);
        U64 zone = CENTER_FILES & (c == WHITE ? 0x00000000FFFFFF00ULL : 0x00FFFFFF00000000ULL);
        int space = popcnt(zone & ~ownP & ~pawnAttBB[them]);
        if (space) ADD(c, W_SpaceMG, space, 0);
        // passed pawns that need kings, pieces and attack maps
        bool noEnemyPieces = !enemyPieces;
        U64 ps = passers[c];
        while (ps) {
            int s = poplsb(ps);
            int rr = c == WHITE ? (s >> 3) : 7 - (s >> 3);
            if (rr < 3) {
                if (noEnemyPieces && rr >= 1) goto unstoppable;
                continue;
            }
            {
                int stop = s + (c == WHITE ? 8 : -8);
                int k2 = distance(stop, ksq[them]) * 2 - distance(stop, ksq[c]);
                ADDF(c, W_PasserKingDistEG, (float)(k2 * (rr - 2)) / 2.0f, k2 * TP[W_PasserKingDistEG] * (rr - 2) / 2, 1);
                if (p.all & BIT(stop)) ADDF(c, PASI(1, rr), -0.25f, -(TP[PASI(1, rr)] / 4), 1);
                if (!(forwardFile[c][s] & p.all)) ADD(c, W_PasserFreeEG, rr - 2, 1);
                if (!(attAll[them] & BIT(stop))) ADD(c, W_PasserSafeEG, rr - 2, 1);
                if (rookAttacks(s, p.all) & forwardFile[them][s] & p.bb[c * 6 + ROOK]) ADD(c, W_RookBehindPasserEG, 1, 1);
                if (!noEnemyPieces) continue;
            }
        unstoppable:
            {   // rule of the square: the enemy has only pawns and its king cannot catch this one
                if (forwardFile[c][s] & p.all) continue;
                int promo = (s & 7) + (c == WHITE ? 56 : 0);
                int pdist = min(5, 7 - rr);
                int kdist = distance(ksq[them], promo) - (p.side == them ? 1 : 0);
                if (kdist > pdist) ADD(c, W_UnstoppableEG, 1, 1);
            }
        }
    }
    int mgS = mg[0] - mg[1], egS = eg[0] - eg[1];
    int ph = min(phase, 24);
    int score = (mgS * ph + egS * (24 - ph)) / 24;

    // ---- endgame scaling, mop-up, KBN (shared with the net, see egLayer)
    // The 50-move fade is applied later in evaluate(), after the eval cache.
    int sf = 64, fade = 200;
    bool special = false;
    score = egLayer(p, score, sf, special);
    if (TR && special) tr->skip = true;
    double scale = sf / 64.0 * fade / 200.0;
    if (TR) {
        double fm = ph / 24.0 * scale, fe = (24 - ph) / 24.0 * scale;
        tr->n = 0;
        for (int i = 0; i < tr->nraw; i++) {
            const TraceRaw &r = tr->raw[i];
            double cf = (r.color == WHITE ? 1.0 : -1.0) * r.mult * (r.ph == 0 ? fm : fe);
            tr->e[tr->n++] = {r.idx, (float)cf};
        }
        tr->base = tr->baseMg * fm;
    }
    return score;
}

// =====================================================================
//  EVALUATION: K7 CUSTOM NET (K7NN v1 format from k7_train) -- from NNet9
//
//  768 inputs -> H x2 (SCReLU) -> 1
//  feature = colour*384 + type*64 + square      (White's view, a1 = 0)
//            (colour^1)*384 + type*64 + (sq^56)  (Black's view, board flipped)
//  CLPext numbers pieces colour*6 + type with a1 = 0, so the nets load
//  unchanged. Kings are ordinary features: a king move is two row updates.
// =====================================================================
static int      nnH       = 0;       // hidden size read from the file
static int      nnQA      = 255;
static int      nnQB      = 64;
static int      nnScale   = 400;
static short*   nnW1      = nullptr; // [768][H]
static short*   nnB1      = nullptr; // [H]
static short*   nnW2      = nullptr; // [2H]  side to move, then other
static int      nnB2      = 0;
static bool     nnLoaded  = false;
static bool     nnSimdAcc = false;   // AVX2 accumulator updates usable
static bool     nnSimdOut = false;   // AVX2 output layer usable
static string   nnPath    = "<embedded>";
static string   nnMsg;               // load message, printed after "uciok"

#if defined(__GNUC__) || defined(__clang__)
  #define K7R __restrict
#else
  #define K7R
#endif

// 64-byte aligned allocation (cache line / AVX friendly)
static void* amalloc(size_t n) {
    unsigned char* raw = (unsigned char*)malloc(n + 64 + sizeof(void*));
    if (!raw) return nullptr;
    uintptr_t p = ((uintptr_t)(raw + sizeof(void*)) + 63) & ~(uintptr_t)63;
    ((void**)p)[-1] = raw;
    return (void*)p;
}
static void afree(void* p) { if (p) free(((void**)p)[-1]); }

static unsigned rd32(const unsigned char* p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

static void nnFree() {
    afree(nnW1); afree(nnB1); afree(nnW2);
    nnW1 = nnB1 = nnW2 = nullptr;
    nnH = 0; nnLoaded = false; nnSimdAcc = nnSimdOut = false;
}

// parse a K7NN net from memory (file contents or the embedded net)
static bool nnParse(const unsigned char* d, long fsz, const string &path) {
    nnFree();
    char buf[1400];
    if (fsz < 24) { nnMsg = "info string NetFile: " + path + " is too small to be a K7 net"; return false; }
    if (memcmp(d, "K7NN", 4) != 0 || rd32(d + 4) != 1u) {
        nnMsg = "info string NetFile: " + path + " is not a K7NN v1 net (make it with k7_train)";
        return false;
    }
    int H = (int)rd32(d + 8);
    nnQA    = (int)rd32(d + 12);
    nnQB    = (int)rd32(d + 16);
    nnScale = (int)rd32(d + 20);
    size_t nW1 = (size_t)768 * (size_t)H;
    size_t need = 24 + 2 * (nW1 + (size_t)H + 2 * (size_t)H) + 4;
    if (H <= 0 || H > 4096 || nnQA <= 0 || nnQA > 32767 || nnQB <= 0 || (size_t)fsz != need) {
        nnMsg = "info string NetFile: " + path + " has a bad header or size";
        return false;
    }
    nnW1 = (short*)amalloc(sizeof(short) * nW1);
    nnB1 = (short*)amalloc(sizeof(short) * (size_t)H);
    nnW2 = (short*)amalloc(sizeof(short) * 2 * (size_t)H);
    if (!nnW1 || !nnB1 || !nnW2) { nnFree(); nnMsg = "info string NetFile: out of memory"; return false; }
    size_t off = 24;
    int maxW2 = 0;
    for (size_t i = 0; i < nW1; i++, off += 2)            nnW1[i] = (short)(d[off] | (d[off + 1] << 8));
    for (size_t i = 0; i < (size_t)H; i++, off += 2)      nnB1[i] = (short)(d[off] | (d[off + 1] << 8));
    for (size_t i = 0; i < 2 * (size_t)H; i++, off += 2) {
        nnW2[i] = (short)(d[off] | (d[off + 1] << 8));
        maxW2 = max(maxW2, abs((int)nnW2[i]));
    }
    nnB2 = (int)rd32(d + off);
    nnH = H;
    // SIMD paths give bit-identical results; they need H % 16 == 0, and the
    // output trick needs clamp(v) * w to fit in int16 (QA * |w2| <= 32767)
    nnSimdAcc = K7_AVX2 && (H % 16 == 0);
    nnSimdOut = nnSimdAcc && (long)maxW2 * (long)nnQA <= 32767L;
    nnLoaded = true;
    const char *how = nnSimdOut ? "AVX2" : (nnSimdAcc ? "AVX2 acc, scalar output" : "scalar");
    snprintf(buf, sizeof(buf), "info string NetFile: loaded %s (768 -> %dx2 -> 1, %ld bytes, %s)", path.c_str(), H, fsz, how);
    nnMsg = buf;
    return true;
}

static bool readFile(const string &path, vector<unsigned char> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    out.resize(sz > 0 ? (size_t)sz : 0);
    bool ok = sz <= 0 || fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    return ok;
}

// ---------------------------------------------------------------------
//  EMBEDDED NET + BOOK (incbin): the assembler copies the files into the exe
// ---------------------------------------------------------------------
#ifndef K7_NET_FILE
  #define K7_NET_FILE "k7net.bin"
#endif
#ifndef K7_BOOK_FILE
  #define K7_BOOK_FILE "k7Opennings.bin"
#endif
#ifndef K7_NO_EMBED
  #if defined(_WIN32) || defined(__CYGWIN__)
    #define K7_RODATA ".section .rdata,\"dr\"\n"
  #elif defined(__APPLE__)
    #define K7_RODATA ".const_data\n"
  #else
    #define K7_RODATA ".section .rodata\n"
  #endif
  #if defined(__APPLE__) || (defined(_WIN32) && !defined(_WIN64))
    #define K7_SYM(x) "_" #x
  #else
    #define K7_SYM(x) #x
  #endif
  #define K7_INCBIN(name, file)                                              \
     __asm__(K7_RODATA ".balign 64\n.globl " K7_SYM(name##_data) "\n"        \
             K7_SYM(name##_data) ":\n.incbin \"" file "\"\n"                 \
             ".globl " K7_SYM(name##_end) "\n" K7_SYM(name##_end) ":\n"      \
             ".byte 0\n.text\n");
extern "C" {
extern const unsigned char k7EmbNet_data[], k7EmbNet_end[];
extern const unsigned char k7EmbBook_data[], k7EmbBook_end[];
}
K7_INCBIN(k7EmbNet, K7_NET_FILE)
K7_INCBIN(k7EmbBook, K7_BOOK_FILE)
#endif

static bool isEmbeddedName(const string &s) { return s.empty() || s == "<embedded>" || s == "embedded"; }

// NetFile = <embedded> -> the built-in net, anything else -> that file
static bool nnLoadAny(const string &path) {
    if (isEmbeddedName(path)) {
#ifndef K7_NO_EMBED
        return nnParse(k7EmbNet_data, (long)(k7EmbNet_end - k7EmbNet_data), string("<embedded> (") + K7_NET_FILE + ")");
#else
        nnFree();
        nnMsg = "info string NetFile: this build has no embedded net";
        return false;
#endif
    }
    vector<unsigned char> d;
    if (!readFile(path, d)) { nnFree(); nnMsg = "info string NetFile: cannot open " + path; return false; }
    return nnParse(d.data(), (long)d.size(), path);
}

static inline int nnFeature(int persp, int pc, int s) {
    int color = pc / 6, type = pc % 6;
    if (persp == WHITE) return color * 384 + type * 64 + s;
    return (color ^ 1) * 384 + type * 64 + (s ^ 56);
}
static inline const short* nnRow(int persp, int pc, int s) { return nnW1 + (size_t)nnFeature(persp, pc, s) * (size_t)nnH; }

// full rebuild of one perspective from the board
static void nnRefresh(short* acc, const Pos &p, int persp) {
    memcpy(acc, nnB1, sizeof(short) * (size_t)nnH);
    U64 occ = p.all;
    while (occ) {
        int s = poplsb(occ);
        const short* w = nnRow(persp, p.sq[s], s);
        for (int i = 0; i < nnH; i++) acc[i] = (short)(acc[i] + w[i]);
    }
}

// dst = src - removed rows + added rows, in one pass
static void nnApplyDeltaScalar(short* K7R dst, const short* K7R src, const Dirty &u, int p) {
    int H = nnH;
    if (u.nr == 1 && u.na == 1) {                       // quiet move
        const short* K7R r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* K7R a0 = nnRow(p, u.ap[0], u.as[0]);
        for (int i = 0; i < H; i++) dst[i] = (short)(src[i] - r0[i] + a0[i]);
    } else if (u.nr == 2 && u.na == 1) {                // capture / promotion-capture / ep
        const short* K7R r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* K7R r1 = nnRow(p, u.rp[1], u.rs[1]);
        const short* K7R a0 = nnRow(p, u.ap[0], u.as[0]);
        for (int i = 0; i < H; i++) dst[i] = (short)(src[i] - r0[i] - r1[i] + a0[i]);
    } else if (u.nr == 2 && u.na == 2) {                // castling
        const short* K7R r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* K7R r1 = nnRow(p, u.rp[1], u.rs[1]);
        const short* K7R a0 = nnRow(p, u.ap[0], u.as[0]);
        const short* K7R a1 = nnRow(p, u.ap[1], u.as[1]);
        for (int i = 0; i < H; i++) dst[i] = (short)(src[i] - r0[i] - r1[i] + a0[i] + a1[i]);
    } else {                                            // null move (nothing changes) or anything else
        memcpy(dst, src, sizeof(short) * (size_t)H);
        for (int r = 0; r < u.nr; r++) { const short* w = nnRow(p, u.rp[r], u.rs[r]); for (int i = 0; i < H; i++) dst[i] = (short)(dst[i] - w[i]); }
        for (int r = 0; r < u.na; r++) { const short* w = nnRow(p, u.ap[r], u.as[r]); for (int i = 0; i < H; i++) dst[i] = (short)(dst[i] + w[i]); }
    }
}

#if K7_AVX2
#define LD(x)    _mm256_loadu_si256((const __m256i*)(x))
#define ST(x, v) _mm256_storeu_si256((__m256i*)(x), (v))

static void nnApplyDeltaAVX2(short* dst, const short* src, const Dirty &u, int p) {
    int H = nnH;
    if (u.nr == 1 && u.na == 1) {
        const short* r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* a0 = nnRow(p, u.ap[0], u.as[0]);
        for (int i = 0; i < H; i += 16)
            ST(dst + i, _mm256_add_epi16(_mm256_sub_epi16(LD(src + i), LD(r0 + i)), LD(a0 + i)));
    } else if (u.nr == 2 && u.na == 1) {
        const short* r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* r1 = nnRow(p, u.rp[1], u.rs[1]);
        const short* a0 = nnRow(p, u.ap[0], u.as[0]);
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_sub_epi16(LD(src + i), LD(r0 + i));
            v = _mm256_sub_epi16(v, LD(r1 + i));
            ST(dst + i, _mm256_add_epi16(v, LD(a0 + i)));
        }
    } else if (u.nr == 2 && u.na == 2) {
        const short* r0 = nnRow(p, u.rp[0], u.rs[0]);
        const short* r1 = nnRow(p, u.rp[1], u.rs[1]);
        const short* a0 = nnRow(p, u.ap[0], u.as[0]);
        const short* a1 = nnRow(p, u.ap[1], u.as[1]);
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_sub_epi16(LD(src + i), LD(r0 + i));
            v = _mm256_sub_epi16(v, LD(r1 + i));
            v = _mm256_add_epi16(v, LD(a0 + i));
            ST(dst + i, _mm256_add_epi16(v, LD(a1 + i)));
        }
    } else {
        nnApplyDeltaScalar(dst, src, u, p);
    }
}

static long long hsum32(__m256i v) {
    int t[8];
    long long s = 0;
    _mm256_storeu_si256((__m256i*)t, v);
    for (int k = 0; k < 8; k++) s += t[k];
    return s;
}

// sum of clamp(a)^2 * w over both perspectives.
// clamp(a) * w fits int16 (checked at load), madd with clamp(a) gives int32
// pairs; flushed to int64 every 32 steps so nothing can overflow.
// Integer math throughout -> exactly the scalar result.
static long long nnOutAVX2(const short* as, const short* ao) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16((short)nnQA);
    const short* w2s = nnW2;
    const short* w2o = nnW2 + nnH;
    __m256i acc = zero;
    long long sum = 0;
    int n = 0;
    for (int i = 0; i < nnH; i += 16) {
        __m256i vs = _mm256_min_epi16(_mm256_max_epi16(LD(as + i), zero), qa);
        __m256i vo = _mm256_min_epi16(_mm256_max_epi16(LD(ao + i), zero), qa);
        __m256i ps = _mm256_mullo_epi16(vs, LD(w2s + i));
        __m256i po = _mm256_mullo_epi16(vo, LD(w2o + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(ps, vs));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(po, vo));
        if (++n == 32) { sum += hsum32(acc); acc = zero; n = 0; }
    }
    return sum + hsum32(acc);
}
#endif

static inline void nnApplyDelta(short* dst, const short* src, const Dirty &u, int p) {
#if K7_AVX2
    if (nnSimdAcc) { nnApplyDeltaAVX2(dst, src, u, p); return; }
#endif
    nnApplyDeltaScalar(dst, src, u, p);
}

// output layer (blocks of 64 keep partial sums inside int32)
static long long nnOutScalar(const short* as, const short* ao) {
    const short* K7R w2s = nnW2;
    const short* K7R w2o = nnW2 + nnH;
    long long sum = 0;
    int H = nnH, QA = nnQA;
    for (int blk = 0; blk < H; blk += 64) {
        int end = min(blk + 64, H), s32 = 0;
        for (int i = blk; i < end; i++) {
            int cs = as[i] < 0 ? 0 : (as[i] > QA ? QA : as[i]);
            int co = ao[i] < 0 ? 0 : (ao[i] > QA ? QA : ao[i]);
            s32 += cs * cs * w2s[i] + co * co * w2o[i];
        }
        sum += s32;
    }
    return sum;
}

// net output in centipawns, side to move. as = side to move's accumulator.
static int nnOutput(const short* as, const short* ao) {
    long long sum;
#if K7_AVX2
    if (nnSimdOut) sum = nnOutAVX2(as, ao);
    else
#endif
    sum = nnOutScalar(as, ao);
    long long out = sum / nnQA + nnB2;
    out = out * nnScale / ((long long)nnQA * nnQB);
    return (int)max(-20000LL, min(20000LL, out));
}

// ---------------------------------------------------------------------
//  Eval cache (shared by all threads, lockless: one 64-bit word per entry
//  = upper 48 hash bits | score + 32768). Works for the net and for the
//  handcrafted fallback; holds the score before the 50-move fade.
// ---------------------------------------------------------------------
const int EVAL_CACHE_SIZE = 1 << 20;
static atomic<U64> *evalCache = nullptr;
static bool useEvalCache = true;
static bool useEgScale = true;     // endgame layer on top of the net
static bool useFifty = true;       // 50-move fade
static void evalCacheClear() {
    if (!evalCache) evalCache = new atomic<U64>[EVAL_CACHE_SIZE];
    for (int i = 0; i < EVAL_CACHE_SIZE; i++) evalCache[i].store(0, memory_order_relaxed);
}

// ---------------------------------------------------------------------
//  Transposition table: clusters of 4 entries, lockless (key stored XOR data)
// ---------------------------------------------------------------------
enum { B_NONE = 0, B_UPPER = 1, B_LOWER = 2, B_EXACT = 3 };
struct TTEntry { atomic<U64> keyx; atomic<U64> data; };
struct TTCluster { TTEntry e[4]; };
TTCluster *TT = nullptr;
U64 ttClusters = 0;
uint8_t ttAge = 0;

struct TTData { int score, eval, depth, bound; Move move; };

static inline U64 ttPack(int score, int eval, Move m, int depth, int bound, int age) {
    return (U64)(uint16_t)(int16_t)score | ((U64)(uint16_t)(int16_t)eval << 16) | ((U64)m << 32) |
           ((U64)(uint8_t)depth << 48) | ((U64)((bound & 3) | (age << 2)) << 56);
}
static inline void ttUnpack(U64 d, TTData &t) {
    t.score = (int16_t)(d & 0xFFFF); t.eval = (int16_t)((d >> 16) & 0xFFFF); t.move = (Move)((d >> 32) & 0xFFFF);
    t.depth = (int)((d >> 48) & 0xFF); t.bound = (int)((d >> 56) & 3);
}
static inline int ttEntryAge(U64 d) { return (int)(d >> 58); }

static void ttResize(int mb) {
    delete[] TT;
    ttClusters = max<U64>(1024, (U64)mb * 1024 * 1024 / sizeof(TTCluster));
    TT = new TTCluster[ttClusters];
    for (U64 i = 0; i < ttClusters; i++) for (int j = 0; j < 4; j++) { TT[i].e[j].keyx = 0; TT[i].e[j].data = 0; }
}
static void ttClear() {
    for (U64 i = 0; i < ttClusters; i++) for (int j = 0; j < 4; j++) {
        TT[i].e[j].keyx.store(0, memory_order_relaxed); TT[i].e[j].data.store(0, memory_order_relaxed);
    }
}
static inline TTCluster *ttCluster(U64 key) { return &TT[(U64)(((unsigned __int128)key * ttClusters) >> 64)]; }

const int INF = 32000, MATE = 31000, MATE_BOUND = 30000, NO_EVAL = -32001;
static inline int toTT(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
static inline int fromTT(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }

static bool ttProbe(U64 key, TTData &t, int ply) {
    TTCluster *c = ttCluster(key);
    for (int j = 0; j < 4; j++) {
        U64 d = c->e[j].data.load(memory_order_relaxed), k = c->e[j].keyx.load(memory_order_relaxed);
        if ((k ^ d) == key && d) { ttUnpack(d, t); t.score = fromTT(t.score, ply); return true; }
    }
    return false;
}
static void ttStore(U64 key, int depth, int score, int eval, int bound, Move m, int ply) {
    TTCluster *c = ttCluster(key);
    TTEntry *slot = nullptr; int worst = 1 << 30;
    for (int j = 0; j < 4; j++) {
        U64 d = c->e[j].data.load(memory_order_relaxed), k = c->e[j].keyx.load(memory_order_relaxed);
        if (!d) { if (worst > -1000) { slot = &c->e[j]; worst = -1000; } continue; }
        if ((k ^ d) == key) {
            TTData old; ttUnpack(d, old);
            if (!m) m = old.move;
            if (bound != B_EXACT && depth + 4 < old.depth && ttEntryAge(d) == ttAge) return;   // keep the deeper result
            slot = &c->e[j]; break;
        }
        int ageDiff = (ttAge - ttEntryAge(d)) & 63;
        int val = (int)((d >> 48) & 0xFF) - 8 * ageDiff;
        if (val < worst) { worst = val; slot = &c->e[j]; }
    }
    U64 d = ttPack(toTT(score, ply), eval, m, max(0, depth), bound, ttAge);
    slot->data.store(d, memory_order_relaxed);
    slot->keyx.store(key ^ d, memory_order_relaxed);
}
static int hashfull() {
    int cnt = 0;
    for (int i = 0; i < 250; i++) for (int j = 0; j < 4; j++) {
        U64 d = TT[i].e[j].data.load(memory_order_relaxed);
        if (d && ttEntryAge(d) == ttAge) cnt++;
    }
    return cnt;
}

// ---------------------------------------------------------------------
//  Search settings: UCI spin options "S_<name>" for SPSA / LadderTuner
// ---------------------------------------------------------------------
#define SEARCH_PARAMS \
    P(RfpDepth,          8,    4,    14) \
    P(RfpMargin,        75,   30,   150) \
    P(RfpImproving,     60,    0,   120) \
    P(RazorDepth,        3,    1,     6) \
    P(RazorMargin,     220,  100,   400) \
    P(NmpBase,           4,    2,     6) \
    P(NmpDepthDiv,       4,    2,     8) \
    P(NmpEvalDiv,      200,   80,   400) \
    P(NmpVerifyDepth,   12,    8,    20) \
    P(ProbcutDepth,      5,    3,    10) \
    P(ProbcutMargin,   200,   80,   400) \
    P(IirDepth,          4,    2,     8) \
    P(LmpBase,           3,    1,     8) \
    P(FutDepth,          8,    4,    12) \
    P(FutBase,          90,   30,   200) \
    P(FutMul,           85,   30,   200) \
    P(HistPruneDepth,    6,    2,    10) \
    P(HistPrune,      3000,  500,  8000) \
    P(SeeQuiet,         55,   20,   120) \
    P(SeeCapture,       95,   40,   200) \
    P(LmrBase,          80,   20,   150) \
    P(LmrDiv,          230,  150,   400) \
    P(LmrHistDiv,     8000, 2000, 20000) \
    P(SeDepth,           7,    4,    12) \
    P(SeMargin,          2,    1,     5) \
    P(SeDouble,         20,    0,    60) \
    P(AspDelta,         20,    8,    60) \
    P(QsDelta,         180,   50,   400) \
    P(HistBonusMul,    170,   50,   400) \
    P(HistBonusMax,   1700,  500,  4000) \
    P(CorrWeight,      256,    0,   512) \
    P(TmDrop,          130,  100,   200) \
    P(TmDropBig,       160,  100,   250)

enum {
#define P(n, v, lo, hi) SP_##n,
    SEARCH_PARAMS
#undef P
    NUM_SP
};
struct SearchParamDef { const char *name; int def, lo, hi; };
static const SearchParamDef SPDEF[NUM_SP] = {
#define P(n, v, lo, hi) { #n, v, lo, hi },
    SEARCH_PARAMS
#undef P
};
static int SPV[NUM_SP];
#define SP(n) SPV[SP_##n]

const int MAXPLY = 128;
const int SEEVAL[6] = {100, 320, 330, 500, 950, 0};
int lmrTab[64][64];
static void initLmr() {
    for (int d = 0; d < 64; d++) for (int m = 0; m < 64; m++)
        lmrTab[d][m] = (d && m) ? (int)(SP(LmrBase) / 100.0 + log(d) * log(m) / (SP(LmrDiv) / 100.0)) : 0;
}

// ---------------------------------------------------------------------
//  Per-thread search state
// ---------------------------------------------------------------------
const int PAWN_HIST_SIZE = 1024;
const int CORR_SIZE = 16384, CORR_GRAIN = 256, CORR_MAX = 64 * CORR_GRAIN;

struct ThreadData {
    int id = 0;
    atomic<U64> nodes{0};
    int selDepth = 0;
    Move killers[MAXPLY + 2][2];
    Move counterMove[12][64];
    int histTab[2][64][64];
    int16_t contHist[12][64][12][64];
    int16_t capHist[12][64][6];
    int16_t pawnHist[PAWN_HIST_SIZE][12][64];
    int corrHist[2][CORR_SIZE];
    Move pvTable[MAXPLY + 2][MAXPLY + 2];
    int pvLen[MAXPLY + 2];
    int evalStack[MAXPLY + 2];
    int stackPc[MAXPLY + 2], stackTo[MAXPLY + 2];
    Move stackMove[MAXPLY + 2];
    int doubleExt[MAXPLY + 2];
    U64 keyHist[1024 + MAXPLY + 8];
    int histBase = 0;
    U64 rootNodes[4096];
    PawnEntry pawnTab[PAWN_HASH];
    // net accumulators: slot = search ply, [ply][perspective][H]
    short *acc = nullptr;
    int accH = 0;
    bool accValid[MAXPLY + 4][2];
    Dirty dirty[MAXPLY + 4];       // move that led to the position at this ply
    void accAlloc() {
        if (accH == nnH && acc) return;
        afree(acc); acc = nullptr; accH = 0;
        if (!nnH) return;
        acc = (short *)amalloc(sizeof(short) * (size_t)(MAXPLY + 4) * 2 * (size_t)nnH);
        accH = nnH;
    }
    inline short *accAt(int ply, int persp) { return acc + ((size_t)ply * 2 + persp) * (size_t)accH; }
    ~ThreadData() { afree(acc); }
    void clearAll() {
        memset(killers, 0, sizeof(killers)); memset(counterMove, 0, sizeof(counterMove));
        memset(histTab, 0, sizeof(histTab)); memset(contHist, 0, sizeof(contHist));
        memset(capHist, 0, sizeof(capHist)); memset(corrHist, 0, sizeof(corrHist)); memset(pawnHist, 0, sizeof(pawnHist));
        memset(pawnTab, 0, sizeof(pawnTab));
    }
};
static vector<ThreadData *> threads;
static int numThreads = 1;

static void setThreads(int n) {
    n = max(1, min(64, n));
    while ((int)threads.size() < n) { ThreadData *t = new ThreadData(); t->id = (int)threads.size(); t->clearAll(); t->accAlloc(); threads.push_back(t); }
    while ((int)threads.size() > n) { delete threads.back(); threads.pop_back(); }
    numThreads = n;
}
static U64 totalNodes() { U64 n = 0; for (ThreadData *t : threads) n += t->nodes.load(memory_order_relaxed); return n; }

// ---------------------------------------------------------------------
//  evaluate(): net (or handcrafted fallback) + endgame layer, eval cache,
//  then the 50-move fade. Side-to-move point of view.
// ---------------------------------------------------------------------

// A child position was made at "ply": its accumulator is now stale.
static inline void accPush(ThreadData &t, int ply, const Pos &c) {
    t.accValid[ply][0] = t.accValid[ply][1] = false;
    t.dirty[ply] = c.dirty;
}
// Root of a search (or a lone eval): build both perspectives from scratch.
static void accRoot(ThreadData &t, const Pos &p) {
    t.accValid[0][0] = t.accValid[0][1] = false;
    if (!nnLoaded) return;
    t.accAlloc();
    for (int c = 0; c < 2; c++) { nnRefresh(t.accAt(0, c), p, c); t.accValid[0][c] = true; }
}
// Bring the accumulator at "ply" up to date: replay the moves from the
// nearest computed ancestor (a full rebuild only if none is close).
static void accUpdate(ThreadData &t, const Pos &p, int ply, int persp) {
    if (t.accValid[ply][persp]) return;
    int j = ply;
    while (!t.accValid[j][persp]) {
        if (j == 0 || ply - j >= 32) { nnRefresh(t.accAt(ply, persp), p, persp); t.accValid[ply][persp] = true; return; }
        j--;
    }
    for (int k = j; k < ply; k++) {
        nnApplyDelta(t.accAt(k + 1, persp), t.accAt(k, persp), t.dirty[k + 1], persp);
        t.accValid[k + 1][persp] = true;
    }
}

static int evaluate(ThreadData &t, const Pos &p, int ply) {
    int s = 0;
    bool hit = false;
    atomic<U64> *e = nullptr;
    if (useEvalCache) {
        e = &evalCache[p.key & (EVAL_CACHE_SIZE - 1)];
        U64 v = e->load(memory_order_relaxed);
        if (v && (v >> 16) == (p.key >> 16)) { s = (int)(v & 0xFFFF) - 32768; hit = true; }
    }
    if (!hit) {
        if (nnLoaded) {
            accUpdate(t, p, ply, WHITE);
            accUpdate(t, p, ply, BLACK);
            s = nnOutput(t.accAt(ply, p.side), t.accAt(ply, p.side ^ 1));
            if (useEgScale) {
                int w = p.side == WHITE ? s : -s, sf; bool special;
                w = egLayer(p, w, sf, special);
                s = p.side == WHITE ? w : -w;
            }
        } else {
            int w = evalCore<false>(p, nullptr, t.pawnTab);
            s = (p.side == WHITE ? w : -w) + TP[W_Tempo];
        }
        s = max(-29000, min(29000, s));
        if (e) e->store(((p.key >> 16) << 16) | (U64)(unsigned)(s + 32768), memory_order_relaxed);
    }
    if (useFifty) s = s * (200 - min(p.half, 100)) / 200;
    return s;
}

atomic<bool> stopFlag(false);
chrono::steady_clock::time_point startTime;
long long softLimit = 0, hardLimit = 0;
bool timeLimited = false;
bool fixedMoveTime = false;
U64 nodeLimit = 0;
bool useSingular = true;
U64 gameKeys[1024 + 8];
int gameLen = 0;

static inline long long elapsedMs() {
    return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - startTime).count();
}
static inline void countNode(ThreadData &t) {
    U64 n = t.nodes.load(memory_order_relaxed) + 1;
    t.nodes.store(n, memory_order_relaxed);
    if (t.id == 0 && (n & 2047) == 0) {
        if (timeLimited && elapsedMs() >= hardLimit) stopFlag = true;
        if (nodeLimit && totalNodes() >= nodeLimit) stopFlag = true;
    }
}

static bool see(const Pos &p, Move m, int threshold) {
    int fl = mFlag(m);
    if (fl == F_EP || fl == F_OO || fl == F_OOO || (fl & 8)) return 0 >= threshold;
    int from = mFrom(m), to = mTo(m);
    int swap = (p.sq[to] != EMPTY ? SEEVAL[ptype(p.sq[to])] : 0) - threshold;
    if (swap < 0) return false;
    swap = SEEVAL[ptype(p.sq[from])] - swap;
    if (swap <= 0) return true;
    U64 occ = p.all ^ BIT(from) ^ BIT(to);
    int stm = p.side;
    U64 attackers = attackersTo(p, to, occ);
    U64 diag = p.bb[BISHOP] | p.bb[6 + BISHOP] | p.bb[QUEEN] | p.bb[6 + QUEEN];
    U64 orth = p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN];
    int res = 1;
    while (true) {
        stm ^= 1;
        attackers &= occ;
        U64 stmAtt = attackers & p.occ[stm];
        if (!stmAtt) break;
        res ^= 1;
        U64 bb;
        if ((bb = stmAtt & p.bb[stm * 6 + PAWN])) {
            if ((swap = SEEVAL[PAWN] - swap) < res) break;
            occ ^= bb & (0 - bb); attackers |= bishopAttacks(to, occ) & diag;
        } else if ((bb = stmAtt & p.bb[stm * 6 + KNIGHT])) {
            if ((swap = SEEVAL[KNIGHT] - swap) < res) break;
            occ ^= bb & (0 - bb);
        } else if ((bb = stmAtt & p.bb[stm * 6 + BISHOP])) {
            if ((swap = SEEVAL[BISHOP] - swap) < res) break;
            occ ^= bb & (0 - bb); attackers |= bishopAttacks(to, occ) & diag;
        } else if ((bb = stmAtt & p.bb[stm * 6 + ROOK])) {
            if ((swap = SEEVAL[ROOK] - swap) < res) break;
            occ ^= bb & (0 - bb); attackers |= rookAttacks(to, occ) & orth;
        } else if ((bb = stmAtt & p.bb[stm * 6 + QUEEN])) {
            if ((swap = SEEVAL[QUEEN] - swap) < res) break;
            occ ^= bb & (0 - bb); attackers |= (bishopAttacks(to, occ) & diag) | (rookAttacks(to, occ) & orth);
        } else {
            return (attackers & ~p.occ[stm]) ? res ^ 1 : res;
        }
    }
    return res;
}

static inline bool nonPawnMat(const Pos &p, int c) {
    return p.bb[c * 6 + KNIGHT] | p.bb[c * 6 + BISHOP] | p.bb[c * 6 + ROOK] | p.bb[c * 6 + QUEEN];
}
static inline bool isRepetition(const ThreadData &t, const Pos &p, int idx) {
    int stop = max(0, idx - p.half);
    for (int i = idx - 4; i >= stop; i -= 2) if (t.keyHist[i] == p.key) return true;
    return false;
}
static inline bool insufficient(const Pos &p) {
    if (p.bb[PAWN] | p.bb[6 + PAWN] | p.bb[ROOK] | p.bb[6 + ROOK] | p.bb[QUEEN] | p.bb[6 + QUEEN]) return false;
    return popcnt(p.bb[KNIGHT] | p.bb[6 + KNIGHT] | p.bb[BISHOP] | p.bb[6 + BISHOP]) <= 1;
}

// correction history: how far the static eval tends to be off for this pawn structure
static inline int correctedEval(const ThreadData &t, const Pos &p, int raw) {
    int c = t.corrHist[p.side][p.pawnKey & (CORR_SIZE - 1)];
    int v = raw + (int)((long long)c * SP(CorrWeight) / (256LL * CORR_GRAIN));
    return max(-MATE_BOUND + 1, min(MATE_BOUND - 1, v));
}
static inline void updateCorrection(ThreadData &t, const Pos &p, int depth, int diff) {
    int &c = t.corrHist[p.side][p.pawnKey & (CORR_SIZE - 1)];
    int w = min(16, depth + 1);
    int target = max(-CORR_MAX, min(CORR_MAX, diff * CORR_GRAIN));
    c = (c * (256 - w) + target * w) / 256;
    c = max(-CORR_MAX, min(CORR_MAX, c));
}

static inline int quietScore(const ThreadData &t, const Pos &p, Move m, int ply) {
    int pc = p.sq[mFrom(m)], to = mTo(m);
    int s = t.histTab[p.side][mFrom(m)][to];
    if (ply >= 1 && t.stackPc[ply - 1] >= 0) s += t.contHist[t.stackPc[ply - 1]][t.stackTo[ply - 1]][pc][to];
    if (ply >= 2 && t.stackPc[ply - 2] >= 0) s += t.contHist[t.stackPc[ply - 2]][t.stackTo[ply - 2]][pc][to];
    if (ply >= 4 && t.stackPc[ply - 4] >= 0) s += t.contHist[t.stackPc[ply - 4]][t.stackTo[ply - 4]][pc][to] / 2;
    s += t.pawnHist[p.pawnKey & (PAWN_HIST_SIZE - 1)][pc][to];
    return s;
}

static void scoreMoves(const ThreadData &t, const Pos &p, MoveList &ml, Move ttMove, int ply) {
    Move cm = (ply >= 1 && t.stackPc[ply - 1] >= 0) ? t.counterMove[t.stackPc[ply - 1]][t.stackTo[ply - 1]] : 0;
    for (int i = 0; i < ml.n; i++) {
        Move m = ml.m[i];
        if (m == ttMove) { ml.s[i] = 1 << 30; continue; }
        if (isCap(m) || isPromo(m)) {
            int victim = mFlag(m) == F_EP ? PAWN : (p.sq[mTo(m)] != EMPTY ? ptype(p.sq[mTo(m)]) : 0);
            int attacker = ptype(p.sq[mFrom(m)]);
            int base = isCap(m) ? SEEVAL[victim] * 16 + t.capHist[p.sq[mFrom(m)]][mTo(m)][victim] / 16 : 0;
            if (isPromo(m)) base += promoType(m) == QUEEN ? 15000 : -20000;
            bool good = isPromo(m) ? promoType(m) == QUEEN : see(p, m, -50);
            ml.s[i] = good ? (1 << 28) + base - attacker : -(1 << 20) + base - attacker;
        } else if (m == t.killers[ply][0]) ml.s[i] = (1 << 27);
        else if (m == t.killers[ply][1]) ml.s[i] = (1 << 27) - 1;
        else if (m == cm) ml.s[i] = (1 << 27) - 2;
        else ml.s[i] = quietScore(t, p, m, ply);
    }
}
static inline Move pickMove(MoveList &ml, int i) {
    int best = i;
    for (int j = i + 1; j < ml.n; j++) if (ml.s[j] > ml.s[best]) best = j;
    swap(ml.m[i], ml.m[best]); swap(ml.s[i], ml.s[best]);
    return ml.m[i];
}
static inline void gravity(int &h, int bonus) { h += bonus - h * abs(bonus) / 16384; }
static inline void gravity16(int16_t &h, int bonus) { int v = h; v += bonus - v * abs(bonus) / 16384; h = (int16_t)max(-16000, min(16000, v)); }

static void updateQuietHistory(ThreadData &t, const Pos &p, Move m, int ply, int bonus) {
    int pc = p.sq[mFrom(m)], to = mTo(m);
    gravity(t.histTab[p.side][mFrom(m)][to], bonus);
    if (ply >= 1 && t.stackPc[ply - 1] >= 0) gravity16(t.contHist[t.stackPc[ply - 1]][t.stackTo[ply - 1]][pc][to], bonus);
    if (ply >= 2 && t.stackPc[ply - 2] >= 0) gravity16(t.contHist[t.stackPc[ply - 2]][t.stackTo[ply - 2]][pc][to], bonus);
    if (ply >= 4 && t.stackPc[ply - 4] >= 0) gravity16(t.contHist[t.stackPc[ply - 4]][t.stackTo[ply - 4]][pc][to], bonus / 2);
    gravity16(t.pawnHist[p.pawnKey & (PAWN_HIST_SIZE - 1)][pc][to], bonus);
}
static void updateCapHistory(ThreadData &t, const Pos &p, Move m, int bonus) {
    if (!isCap(m)) return;
    int victim = mFlag(m) == F_EP ? PAWN : ptype(p.sq[mTo(m)]);
    gravity16(t.capHist[p.sq[mFrom(m)]][mTo(m)][victim], bonus);
}

static int qsearch(ThreadData &t, const Pos &p, int alpha, int beta, int ply) {
    countNode(t);
    if (stopFlag) return 0;
    if (ply > t.selDepth) t.selDepth = ply;
    bool chk = inCheck(p);
    if (ply >= MAXPLY) return chk ? 0 : evaluate(t, p, ply);
    bool pvNode = beta - alpha > 1;

    TTData tt;
    bool hit = ttProbe(p.key, tt, ply);
    Move ttMove = hit ? tt.move : 0;
    if (hit && !pvNode) {
        if (tt.bound == B_EXACT || (tt.bound == B_LOWER && tt.score >= beta) || (tt.bound == B_UPPER && tt.score <= alpha)) return tt.score;
    }
    int best = -INF, standPat = NO_EVAL, rawEval = NO_EVAL;
    if (!chk) {
        rawEval = (hit && tt.eval > NO_EVAL + 1) ? tt.eval : evaluate(t, p, ply);
        standPat = correctedEval(t, p, rawEval);
        if (hit && ((tt.bound == B_LOWER && tt.score > standPat) || (tt.bound == B_UPPER && tt.score < standPat))) standPat = tt.score;
        if (standPat >= beta) return standPat;
        if (standPat > alpha) alpha = standPat;
        best = standPat;
    }
    MoveList ml; genMoves(p, ml, !chk);
    scoreMoves(t, p, ml, ttMove, min(ply, MAXPLY));
    Move bestMove = 0; int legal = 0; int oldAlpha = alpha;
    Pos c;
    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        if (!chk) {
            if (!isPromo(m)) {
                int victim = mFlag(m) == F_EP ? PAWN : ptype(p.sq[mTo(m)]);
                if (standPat + SEEVAL[victim] + SP(QsDelta) <= alpha) continue;
            }
            if (!see(p, m, 0)) continue;
        }
        if (!makeMove(p, m, c)) continue;
        legal++;
        accPush(t, ply + 1, c);
        int s = -qsearch(t, c, -beta, -alpha, ply + 1);
        if (stopFlag) return 0;
        if (s > best) {
            best = s;
            if (s > alpha) {
                alpha = s; bestMove = m;
                if (s >= beta) break;
            }
        }
    }
    if (chk && !legal) return -MATE + ply;
    ttStore(p.key, 0, best, rawEval == NO_EVAL ? NO_EVAL + 1 : rawEval, best >= beta ? B_LOWER : (alpha > oldAlpha ? B_EXACT : B_UPPER), bestMove, ply);
    return best;
}

static int negamax(ThreadData &t, const Pos &p, int alpha, int beta, int depth, int ply, bool cutNode, Move excluded = 0) {
    bool pvNode = beta - alpha > 1;
    bool root = ply == 0;
    t.pvLen[ply] = ply;
    if (ply >= MAXPLY) return evaluate(t, p, ply);
    bool chk = inCheck(p);
    if (chk) depth++;
    if (depth <= 0) return qsearch(t, p, alpha, beta, ply);
    countNode(t);
    if (stopFlag) return 0;
    if (ply > t.selDepth) t.selDepth = ply;
    int idx = t.histBase + ply;

    if (!root) {
        if (p.half >= 100 || insufficient(p) || isRepetition(t, p, idx)) return 0;
        alpha = max(alpha, -MATE + ply);
        beta = min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    TTData tt;
    bool hit = ttProbe(p.key, tt, ply);
    Move ttMove = hit ? tt.move : 0;
    int ttScore = hit ? tt.score : 0;
    int ttBound = hit ? tt.bound : B_NONE;
    int ttDepth = hit ? tt.depth : 0;
    if (hit && !pvNode && !excluded && ttDepth >= depth && ttBound != B_NONE) {
        if (ttBound == B_EXACT || (ttBound == B_LOWER && ttScore >= beta) || (ttBound == B_UPPER && ttScore <= alpha)) {
            if (ttMove && !isCap(ttMove) && !isPromo(ttMove) && ttScore >= beta) {
                if (t.killers[ply][0] != ttMove) { t.killers[ply][1] = t.killers[ply][0]; t.killers[ply][0] = ttMove; }
            }
            return ttScore;
        }
    }

    int rawEval = NO_EVAL, staticEval = NO_EVAL, eval = NO_EVAL;
    if (!chk) {
        rawEval = (hit && tt.eval > NO_EVAL + 1) ? tt.eval : evaluate(t, p, ply);
        staticEval = eval = correctedEval(t, p, rawEval);
        if (hit && ttBound != B_NONE && ((ttBound == B_LOWER && ttScore > eval) || (ttBound == B_UPPER && ttScore < eval) || ttBound == B_EXACT)) eval = ttScore;
        if (!hit) ttStore(p.key, -1, NO_EVAL + 1, rawEval, B_NONE, 0, ply);
    }
    t.evalStack[ply] = chk ? NO_EVAL : staticEval;
    bool improving = false;
    if (!chk && ply >= 2) {
        if (t.evalStack[ply - 2] != NO_EVAL) improving = staticEval > t.evalStack[ply - 2];
        else if (ply >= 4 && t.evalStack[ply - 4] != NO_EVAL) improving = staticEval > t.evalStack[ply - 4];
        else improving = true;
    }
    t.killers[ply + 1][0] = t.killers[ply + 1][1] = 0;

    if (!pvNode && !chk && !excluded) {
        // reverse futility
        if (depth <= SP(RfpDepth) && eval - (SP(RfpMargin) * depth - SP(RfpImproving) * improving) >= beta && abs(eval) < MATE_BOUND)
            return (eval + beta) / 2;
        // razoring
        if (depth <= SP(RazorDepth) && eval + SP(RazorMargin) * depth <= alpha) {
            int v = qsearch(t, p, alpha, alpha + 1, ply);
            if (v <= alpha) return v;
        }
        // null move
        if (depth >= 3 && eval >= beta && t.stackMove[ply - 1 >= 0 ? ply - 1 : 0] != 0 && nonPawnMat(p, p.side) && beta > -MATE_BOUND) {
            int R = SP(NmpBase) + depth / SP(NmpDepthDiv) + min((eval - beta) / SP(NmpEvalDiv), 3);
            Pos c; makeNull(p, c);
            accPush(t, ply + 1, c);
            t.stackMove[ply] = 0; t.stackPc[ply] = -1; t.stackTo[ply] = 0;
            t.keyHist[idx + 1] = c.key;
            t.doubleExt[ply + 1] = t.doubleExt[ply];
            int s = -negamax(t, c, -beta, -beta + 1, depth - R, ply + 1, !cutNode);
            if (stopFlag) return 0;
            if (s >= beta) {
                if (s >= MATE_BOUND) s = beta;
                if (depth < SP(NmpVerifyDepth)) return s;
                int v = negamax(t, p, beta - 1, beta, depth - R, ply, false);   // verification
                if (v >= beta) return s;
            }
        }
        // ProbCut: a good capture that beats beta by a margin at reduced depth
        int pcBeta = beta + SP(ProbcutMargin);
        if (depth >= SP(ProbcutDepth) && abs(beta) < MATE_BOUND && !(hit && ttDepth >= depth - 3 && ttScore < pcBeta)) {
            MoveList pl; genMoves(p, pl, true);
            scoreMoves(t, p, pl, ttMove, ply);
            Pos c;
            for (int i = 0; i < pl.n; i++) {
                Move m = pickMove(pl, i);
                if (!see(p, m, pcBeta - staticEval)) continue;
                if (!makeMove(p, m, c)) continue;
                accPush(t, ply + 1, c);
                t.stackMove[ply] = m; t.stackPc[ply] = p.sq[mFrom(m)]; t.stackTo[ply] = mTo(m);
                t.keyHist[idx + 1] = c.key;
                t.doubleExt[ply + 1] = t.doubleExt[ply];
                int s = -qsearch(t, c, -pcBeta, -pcBeta + 1, ply + 1);
                if (s >= pcBeta) s = -negamax(t, c, -pcBeta, -pcBeta + 1, depth - 4, ply + 1, !cutNode);
                if (stopFlag) return 0;
                if (s >= pcBeta) {
                    ttStore(p.key, depth - 3, s, rawEval, B_LOWER, m, ply);
                    return s;
                }
            }
        }
    }
    // internal iterative reduction
    if (depth >= SP(IirDepth) && !ttMove && (pvNode || cutNode) && !excluded) depth--;

    // singular extension: is the TT move much better than every other move?
    int ttExt = 0;
    if (useSingular && !root && !excluded && depth >= SP(SeDepth) && ttMove && (ttBound & B_LOWER)
        && ttDepth >= depth - 3 && abs(ttScore) < MATE_BOUND) {
        int sBeta = ttScore - SP(SeMargin) * depth;
        int sv = negamax(t, p, sBeta - 1, sBeta, (depth - 1) / 2, ply, cutNode, ttMove);
        if (stopFlag) return 0;
        t.pvLen[ply] = ply;
        if (sv < sBeta) {
            ttExt = 1;
            if (!pvNode && sv < sBeta - SP(SeDouble) && t.doubleExt[ply] < 6) ttExt = 2;
        } else if (sBeta >= beta) return sBeta;          // multi-cut: several moves beat beta
        else if (ttScore >= beta) ttExt = -1;            // TT move not singular: search it a bit less
    }

    MoveList ml; genMoves(p, ml, false);
    scoreMoves(t, p, ml, ttMove, ply);

    int best = -INF, legal = 0, quietsTried = 0;
    Move bestMove = 0;
    Move quiets[64]; int nq = 0;
    Move caps[32]; int nc = 0;
    int oldAlpha = alpha;
    bool skipQuiets = false;
    Pos c;
    for (int i = 0; i < ml.n; i++) {
        Move m = pickMove(ml, i);
        if (m == excluded) continue;
        bool quiet = !isCap(m) && !isPromo(m);
        if (quiet && skipQuiets) continue;
        int hist = quiet ? quietScore(t, p, m, ply) : 0;

        if (!root && best > -MATE_BOUND && nonPawnMat(p, p.side)) {
            int lmrD = max(0, depth - 1 - (legal > 0 ? lmrTab[min(depth, 63)][min(legal + 1, 63)] : 0));
            if (quiet) {
                if (depth <= 8 && quietsTried >= (SP(LmpBase) + depth * depth) / (2 - improving)) { skipQuiets = true; continue; }
                if (!chk && lmrD <= SP(FutDepth) && eval + SP(FutBase) + SP(FutMul) * lmrD <= alpha) { skipQuiets = true; continue; }
                if (lmrD <= SP(HistPruneDepth) && hist < -SP(HistPrune) * depth) continue;
                if (lmrD <= 8 && !see(p, m, -SP(SeeQuiet) * lmrD)) continue;
            } else {
                if (depth <= 6 && ml.s[i] < (1 << 28) && !see(p, m, -SP(SeeCapture) * depth)) continue;
            }
        }
        if (!makeMove(p, m, c)) continue;
        legal++;
        accPush(t, ply + 1, c);
        if (quiet) quietsTried++;
        t.stackMove[ply] = m; t.stackPc[ply] = p.sq[mFrom(m)]; t.stackTo[ply] = mTo(m);
        t.keyHist[idx + 1] = c.key;
        bool givesCheck = inCheck(c);
        U64 nodesBefore = root ? t.nodes.load(memory_order_relaxed) : 0;

        int ext = m == ttMove ? ttExt : 0;
        int newDepth = depth - 1 + ext;
        t.doubleExt[ply + 1] = t.doubleExt[ply] + (ext >= 2);
        int s;
        if (legal == 1) {
            s = -negamax(t, c, -beta, -alpha, newDepth, ply + 1, false);
        } else {
            int R = 0;
            if (depth >= 3 && legal > 1 + 2 * root) {
                R = lmrTab[min(depth, 63)][min(legal, 63)];
                if (!quiet) R = R / 2;
                if (!pvNode) R++;
                if (cutNode) R++;
                if (!improving) R++;
                if (givesCheck) R--;
                if (m == t.killers[ply][0] || m == t.killers[ply][1]) R--;
                if (quiet) R -= hist / SP(LmrHistDiv);
                if (hit && ttMove && isCap(ttMove) && quiet) R++;
                R = max(0, min(R, newDepth - 1));
            }
            s = -negamax(t, c, -alpha - 1, -alpha, newDepth - R, ply + 1, true);
            if (s > alpha && R > 0) s = -negamax(t, c, -alpha - 1, -alpha, newDepth, ply + 1, !cutNode);
            if (s > alpha && s < beta) s = -negamax(t, c, -beta, -alpha, newDepth, ply + 1, false);
        }
        if (root) t.rootNodes[m & 4095] += t.nodes.load(memory_order_relaxed) - nodesBefore;
        if (stopFlag) return 0;

        if (s > best) {
            best = s;
            if (s > alpha) {
                alpha = s; bestMove = m;
                t.pvTable[ply][ply] = m;
                for (int j = ply + 1; j < t.pvLen[ply + 1]; j++) t.pvTable[ply][j] = t.pvTable[ply + 1][j];
                t.pvLen[ply] = max(t.pvLen[ply + 1], ply + 1);
                if (s >= beta) {
                    int bonus = min(SP(HistBonusMul) * depth - 80, SP(HistBonusMax));
                    if (quiet) {
                        if (t.killers[ply][0] != m) { t.killers[ply][1] = t.killers[ply][0]; t.killers[ply][0] = m; }
                        if (ply >= 1 && t.stackPc[ply - 1] >= 0) t.counterMove[t.stackPc[ply - 1]][t.stackTo[ply - 1]] = m;
                        updateQuietHistory(t, p, m, ply, bonus);
                        for (int j = 0; j < nq; j++) updateQuietHistory(t, p, quiets[j], ply, -bonus);
                    } else updateCapHistory(t, p, m, bonus);
                    for (int j = 0; j < nc; j++) updateCapHistory(t, p, caps[j], -bonus);
                    break;
                }
            }
        }
        if (quiet && nq < 64) quiets[nq++] = m;
        else if (!quiet && nc < 32) caps[nc++] = m;
    }
    if (!legal) return excluded ? alpha : (chk ? -MATE + ply : 0);
    int bound = best >= beta ? B_LOWER : (alpha > oldAlpha ? B_EXACT : B_UPPER);
    if (!excluded) {
        ttStore(p.key, depth, best, rawEval == NO_EVAL ? NO_EVAL + 1 : rawEval, bound, bestMove, ply);
        // teach the correction history when the search disagrees with the static eval
        if (!chk && (!bestMove || (!isCap(bestMove) && !isPromo(bestMove))) && abs(best) < MATE_BOUND
            && !(bound == B_LOWER && best <= staticEval) && !(bound == B_UPPER && best >= staticEval))
            updateCorrection(t, p, depth, best - staticEval + (staticEval - rawEval));
    }
    return best;
}

static string scoreStr(int s) {
    if (s >= MATE_BOUND) return "mate " + to_string((MATE - s + 1) / 2);
    if (s <= -MATE_BOUND) return "mate -" + to_string((MATE + s) / 2);
    return "cp " + to_string(s);
}

int maxDepthLimit = MAXPLY - 4;
atomic<bool> infiniteMode(false);
Move rootBestMove = 0;

// One search thread. Thread 0 reports and manages time; the others help (lazy SMP).
static void iterate(ThreadData &t, Pos root, bool printInfo) {
    bool main = t.id == 0;
    t.nodes = 0;
    for (int i = 0; i < 2; i++) for (int a = 0; a < 64; a++) for (int b = 0; b < 64; b++) t.histTab[i][a][b] /= 2;
    memset(t.killers, 0, sizeof(t.killers));
    memset(t.rootNodes, 0, sizeof(t.rootNodes));
    for (int i = 0; i < MAXPLY + 2; i++) { t.stackMove[i] = 0; t.stackPc[i] = -1; t.stackTo[i] = 0; }
    t.stackMove[0] = 1;  // allow null move below root
    t.doubleExt[0] = 0;
    t.histBase = gameLen;
    for (int i = 0; i <= gameLen; i++) t.keyHist[i] = gameKeys[i];
    accRoot(t, root);                 // net accumulators of the root position
    Move bestMove = 0; int prevScore = 0;
    {
        MoveList ml; genMoves(root, ml, false); Pos c;
        for (int i = 0; i < ml.n; i++) if (makeMove(root, ml.m[i], c)) { bestMove = ml.m[i]; break; }
    }
    if (main) rootBestMove = bestMove;
    int stableCount = 0;
    for (int d = 1 + (main ? 0 : t.id % 2); d <= maxDepthLimit; d++) {
        t.selDepth = 0;
        int delta = SP(AspDelta), alpha = -INF, beta = INF, score;
        if (d >= 5) { alpha = max(-INF, prevScore - delta); beta = min(INF, prevScore + delta); }
        while (true) {
            score = negamax(t, root, alpha, beta, d, 0, false);
            if (stopFlag) break;
            if (score <= alpha) { beta = (alpha + beta) / 2; alpha = max(-INF, score - delta); }
            else if (score >= beta) { beta = min(INF, score + delta); }
            else break;
            delta += delta / 2 + 5;
            if (delta > 1500) { alpha = -INF; beta = INF; }
        }
        if (stopFlag && d > 1) break;
        Move nb = t.pvLen[0] > 0 ? t.pvTable[0][0] : bestMove;
        if (nb == bestMove) stableCount++; else stableCount = 0;
        int lastScore = prevScore;
        bestMove = nb; prevScore = score;
        if (!main) continue;
        rootBestMove = bestMove;
        long long ms = elapsedMs();
        if (printInfo) {
            string pv;
            for (int j = 0; j < t.pvLen[0]; j++) pv += moveStr(t.pvTable[0][j]) + " ";
            U64 n = totalNodes();
            printf("info depth %d seldepth %d score %s nodes %llu nps %llu hashfull %d time %lld pv %s\n",
                   d, t.selDepth, scoreStr(score).c_str(), (unsigned long long)n,
                   (unsigned long long)(n * 1000 / (ms > 0 ? ms : 1)), hashfull(), ms, pv.c_str());
            fflush(stdout);
        }
        if (timeLimited) {
            if (fixedMoveTime) { if (ms >= hardLimit) break; }
            else {
                double stab = stableCount >= 4 ? 0.7 : stableCount >= 2 ? 0.9 : 1.2;
                U64 tn = t.nodes.load(memory_order_relaxed);
                double frac = tn ? (double)t.rootNodes[bestMove & 4095] / (double)tn : 0.5;
                double nodeF = max(0.6, min(1.8, (1.5 - frac) * 1.25));
                double dropF = 1.0;                      // score falling: think longer (from NNet9)
                if (d >= 5 && abs(score) < MATE_BOUND) {
                    int drop = lastScore - score;
                    if (drop > 75) dropF = SP(TmDropBig) / 100.0;
                    else if (drop > 25) dropF = SP(TmDrop) / 100.0;
                }
                if (ms >= (long long)(softLimit * stab * nodeF * dropF)) break;
            }
        }
        if (stopFlag) break;
    }
    if (main) {
        while (infiniteMode && !stopFlag) this_thread::sleep_for(chrono::milliseconds(2));
        stopFlag = true;
    }
}

// Runs a full search on all threads and returns the best move (thread 0's).
static Move searchPosition(const Pos &root, bool printInfo) {
    ttAge = (ttAge + 1) & 63;
    vector<thread> helpers;
    for (int i = 1; i < numThreads; i++) helpers.emplace_back([i, root]() { iterate(*threads[i], root, false); });
    iterate(*threads[0], root, printInfo);
    stopFlag = true;
    for (auto &h : helpers) h.join();
    return rootBestMove;
}

// =====================================================================
//  POLYGLOT OPENING BOOK (from NNet9)
//  Standard .bin format (16-byte entries, sorted by key, big-endian).
// =====================================================================
static const U64 polyRandom[781] = {
    0x9D39247E33776D41ULL, 0x2AF7398005AAA5C7ULL, 0x44DB015024623547ULL, 0x9C15F73E62A76AE2ULL,
    0x75834465489C0C89ULL, 0x3290AC3A203001BFULL, 0x0FBBAD1F61042279ULL, 0xE83A908FF2FB60CAULL,
    0x0D7E765D58755C10ULL, 0x1A083822CEAFE02DULL, 0x9605D5F0E25EC3B0ULL, 0xD021FF5CD13A2ED5ULL,
    0x40BDF15D4A672E32ULL, 0x011355146FD56395ULL, 0x5DB4832046F3D9E5ULL, 0x239F8B2D7FF719CCULL,
    0x05D1A1AE85B49AA1ULL, 0x679F848F6E8FC971ULL, 0x7449BBFF801FED0BULL, 0x7D11CDB1C3B7ADF0ULL,
    0x82C7709E781EB7CCULL, 0xF3218F1C9510786CULL, 0x331478F3AF51BBE6ULL, 0x4BB38DE5E7219443ULL,
    0xAA649C6EBCFD50FCULL, 0x8DBD98A352AFD40BULL, 0x87D2074B81D79217ULL, 0x19F3C751D3E92AE1ULL,
    0xB4AB30F062B19ABFULL, 0x7B0500AC42047AC4ULL, 0xC9452CA81A09D85DULL, 0x24AA6C514DA27500ULL,
    0x4C9F34427501B447ULL, 0x14A68FD73C910841ULL, 0xA71B9B83461CBD93ULL, 0x03488B95B0F1850FULL,
    0x637B2B34FF93C040ULL, 0x09D1BC9A3DD90A94ULL, 0x3575668334A1DD3BULL, 0x735E2B97A4C45A23ULL,
    0x18727070F1BD400BULL, 0x1FCBACD259BF02E7ULL, 0xD310A7C2CE9B6555ULL, 0xBF983FE0FE5D8244ULL,
    0x9F74D14F7454A824ULL, 0x51EBDC4AB9BA3035ULL, 0x5C82C505DB9AB0FAULL, 0xFCF7FE8A3430B241ULL,
    0x3253A729B9BA3DDEULL, 0x8C74C368081B3075ULL, 0xB9BC6C87167C33E7ULL, 0x7EF48F2B83024E20ULL,
    0x11D505D4C351BD7FULL, 0x6568FCA92C76A243ULL, 0x4DE0B0F40F32A7B8ULL, 0x96D693460CC37E5DULL,
    0x42E240CB63689F2FULL, 0x6D2BDCDAE2919661ULL, 0x42880B0236E4D951ULL, 0x5F0F4A5898171BB6ULL,
    0x39F890F579F92F88ULL, 0x93C5B5F47356388BULL, 0x63DC359D8D231B78ULL, 0xEC16CA8AEA98AD76ULL,
    0x5355F900C2A82DC7ULL, 0x07FB9F855A997142ULL, 0x5093417AA8A7ED5EULL, 0x7BCBC38DA25A7F3CULL,
    0x19FC8A768CF4B6D4ULL, 0x637A7780DECFC0D9ULL, 0x8249A47AEE0E41F7ULL, 0x79AD695501E7D1E8ULL,
    0x14ACBAF4777D5776ULL, 0xF145B6BECCDEA195ULL, 0xDABF2AC8201752FCULL, 0x24C3C94DF9C8D3F6ULL,
    0xBB6E2924F03912EAULL, 0x0CE26C0B95C980D9ULL, 0xA49CD132BFBF7CC4ULL, 0xE99D662AF4243939ULL,
    0x27E6AD7891165C3FULL, 0x8535F040B9744FF1ULL, 0x54B3F4FA5F40D873ULL, 0x72B12C32127FED2BULL,
    0xEE954D3C7B411F47ULL, 0x9A85AC909A24EAA1ULL, 0x70AC4CD9F04F21F5ULL, 0xF9B89D3E99A075C2ULL,
    0x87B3E2B2B5C907B1ULL, 0xA366E5B8C54F48B8ULL, 0xAE4A9346CC3F7CF2ULL, 0x1920C04D47267BBDULL,
    0x87BF02C6B49E2AE9ULL, 0x092237AC237F3859ULL, 0xFF07F64EF8ED14D0ULL, 0x8DE8DCA9F03CC54EULL,
    0x9C1633264DB49C89ULL, 0xB3F22C3D0B0B38EDULL, 0x390E5FB44D01144BULL, 0x5BFEA5B4712768E9ULL,
    0x1E1032911FA78984ULL, 0x9A74ACB964E78CB3ULL, 0x4F80F7A035DAFB04ULL, 0x6304D09A0B3738C4ULL,
    0x2171E64683023A08ULL, 0x5B9B63EB9CEFF80CULL, 0x506AACF489889342ULL, 0x1881AFC9A3A701D6ULL,
    0x6503080440750644ULL, 0xDFD395339CDBF4A7ULL, 0xEF927DBCF00C20F2ULL, 0x7B32F7D1E03680ECULL,
    0xB9FD7620E7316243ULL, 0x05A7E8A57DB91B77ULL, 0xB5889C6E15630A75ULL, 0x4A750A09CE9573F7ULL,
    0xCF464CEC899A2F8AULL, 0xF538639CE705B824ULL, 0x3C79A0FF5580EF7FULL, 0xEDE6C87F8477609DULL,
    0x799E81F05BC93F31ULL, 0x86536B8CF3428A8CULL, 0x97D7374C60087B73ULL, 0xA246637CFF328532ULL,
    0x043FCAE60CC0EBA0ULL, 0x920E449535DD359EULL, 0x70EB093B15B290CCULL, 0x73A1921916591CBDULL,
    0x56436C9FE1A1AA8DULL, 0xEFAC4B70633B8F81ULL, 0xBB215798D45DF7AFULL, 0x45F20042F24F1768ULL,
    0x930F80F4E8EB7462ULL, 0xFF6712FFCFD75EA1ULL, 0xAE623FD67468AA70ULL, 0xDD2C5BC84BC8D8FCULL,
    0x7EED120D54CF2DD9ULL, 0x22FE545401165F1CULL, 0xC91800E98FB99929ULL, 0x808BD68E6AC10365ULL,
    0xDEC468145B7605F6ULL, 0x1BEDE3A3AEF53302ULL, 0x43539603D6C55602ULL, 0xAA969B5C691CCB7AULL,
    0xA87832D392EFEE56ULL, 0x65942C7B3C7E11AEULL, 0xDED2D633CAD004F6ULL, 0x21F08570F420E565ULL,
    0xB415938D7DA94E3CULL, 0x91B859E59ECB6350ULL, 0x10CFF333E0ED804AULL, 0x28AED140BE0BB7DDULL,
    0xC5CC1D89724FA456ULL, 0x5648F680F11A2741ULL, 0x2D255069F0B7DAB3ULL, 0x9BC5A38EF729ABD4ULL,
    0xEF2F054308F6A2BCULL, 0xAF2042F5CC5C2858ULL, 0x480412BAB7F5BE2AULL, 0xAEF3AF4A563DFE43ULL,
    0x19AFE59AE451497FULL, 0x52593803DFF1E840ULL, 0xF4F076E65F2CE6F0ULL, 0x11379625747D5AF3ULL,
    0xBCE5D2248682C115ULL, 0x9DA4243DE836994FULL, 0x066F70B33FE09017ULL, 0x4DC4DE189B671A1CULL,
    0x51039AB7712457C3ULL, 0xC07A3F80C31FB4B4ULL, 0xB46EE9C5E64A6E7CULL, 0xB3819A42ABE61C87ULL,
    0x21A007933A522A20ULL, 0x2DF16F761598AA4FULL, 0x763C4A1371B368FDULL, 0xF793C46702E086A0ULL,
    0xD7288E012AEB8D31ULL, 0xDE336A2A4BC1C44BULL, 0x0BF692B38D079F23ULL, 0x2C604A7A177326B3ULL,
    0x4850E73E03EB6064ULL, 0xCFC447F1E53C8E1BULL, 0xB05CA3F564268D99ULL, 0x9AE182C8BC9474E8ULL,
    0xA4FC4BD4FC5558CAULL, 0xE755178D58FC4E76ULL, 0x69B97DB1A4C03DFEULL, 0xF9B5B7C4ACC67C96ULL,
    0xFC6A82D64B8655FBULL, 0x9C684CB6C4D24417ULL, 0x8EC97D2917456ED0ULL, 0x6703DF9D2924E97EULL,
    0xC547F57E42A7444EULL, 0x78E37644E7CAD29EULL, 0xFE9A44E9362F05FAULL, 0x08BD35CC38336615ULL,
    0x9315E5EB3A129ACEULL, 0x94061B871E04DF75ULL, 0xDF1D9F9D784BA010ULL, 0x3BBA57B68871B59DULL,
    0xD2B7ADEEDED1F73FULL, 0xF7A255D83BC373F8ULL, 0xD7F4F2448C0CEB81ULL, 0xD95BE88CD210FFA7ULL,
    0x336F52F8FF4728E7ULL, 0xA74049DAC312AC71ULL, 0xA2F61BB6E437FDB5ULL, 0x4F2A5CB07F6A35B3ULL,
    0x87D380BDA5BF7859ULL, 0x16B9F7E06C453A21ULL, 0x7BA2484C8A0FD54EULL, 0xF3A678CAD9A2E38CULL,
    0x39B0BF7DDE437BA2ULL, 0xFCAF55C1BF8A4424ULL, 0x18FCF680573FA594ULL, 0x4C0563B89F495AC3ULL,
    0x40E087931A00930DULL, 0x8CFFA9412EB642C1ULL, 0x68CA39053261169FULL, 0x7A1EE967D27579E2ULL,
    0x9D1D60E5076F5B6FULL, 0x3810E399B6F65BA2ULL, 0x32095B6D4AB5F9B1ULL, 0x35CAB62109DD038AULL,
    0xA90B24499FCFAFB1ULL, 0x77A225A07CC2C6BDULL, 0x513E5E634C70E331ULL, 0x4361C0CA3F692F12ULL,
    0xD941ACA44B20A45BULL, 0x528F7C8602C5807BULL, 0x52AB92BEB9613989ULL, 0x9D1DFA2EFC557F73ULL,
    0x722FF175F572C348ULL, 0x1D1260A51107FE97ULL, 0x7A249A57EC0C9BA2ULL, 0x04208FE9E8F7F2D6ULL,
    0x5A110C6058B920A0ULL, 0x0CD9A497658A5698ULL, 0x56FD23C8F9715A4CULL, 0x284C847B9D887AAEULL,
    0x04FEABFBBDB619CBULL, 0x742E1E651C60BA83ULL, 0x9A9632E65904AD3CULL, 0x881B82A13B51B9E2ULL,
    0x506E6744CD974924ULL, 0xB0183DB56FFC6A79ULL, 0x0ED9B915C66ED37EULL, 0x5E11E86D5873D484ULL,
    0xF678647E3519AC6EULL, 0x1B85D488D0F20CC5ULL, 0xDAB9FE6525D89021ULL, 0x0D151D86ADB73615ULL,
    0xA865A54EDCC0F019ULL, 0x93C42566AEF98FFBULL, 0x99E7AFEABE000731ULL, 0x48CBFF086DDF285AULL,
    0x7F9B6AF1EBF78BAFULL, 0x58627E1A149BBA21ULL, 0x2CD16E2ABD791E33ULL, 0xD363EFF5F0977996ULL,
    0x0CE2A38C344A6EEDULL, 0x1A804AADB9CFA741ULL, 0x907F30421D78C5DEULL, 0x501F65EDB3034D07ULL,
    0x37624AE5A48FA6E9ULL, 0x957BAF61700CFF4EULL, 0x3A6C27934E31188AULL, 0xD49503536ABCA345ULL,
    0x088E049589C432E0ULL, 0xF943AEE7FEBF21B8ULL, 0x6C3B8E3E336139D3ULL, 0x364F6FFA464EE52EULL,
    0xD60F6DCEDC314222ULL, 0x56963B0DCA418FC0ULL, 0x16F50EDF91E513AFULL, 0xEF1955914B609F93ULL,
    0x565601C0364E3228ULL, 0xECB53939887E8175ULL, 0xBAC7A9A18531294BULL, 0xB344C470397BBA52ULL,
    0x65D34954DAF3CEBDULL, 0xB4B81B3FA97511E2ULL, 0xB422061193D6F6A7ULL, 0x071582401C38434DULL,
    0x7A13F18BBEDC4FF5ULL, 0xBC4097B116C524D2ULL, 0x59B97885E2F2EA28ULL, 0x99170A5DC3115544ULL,
    0x6F423357E7C6A9F9ULL, 0x325928EE6E6F8794ULL, 0xD0E4366228B03343ULL, 0x565C31F7DE89EA27ULL,
    0x30F5611484119414ULL, 0xD873DB391292ED4FULL, 0x7BD94E1D8E17DEBCULL, 0xC7D9F16864A76E94ULL,
    0x947AE053EE56E63CULL, 0xC8C93882F9475F5FULL, 0x3A9BF55BA91F81CAULL, 0xD9A11FBB3D9808E4ULL,
    0x0FD22063EDC29FCAULL, 0xB3F256D8ACA0B0B9ULL, 0xB03031A8B4516E84ULL, 0x35DD37D5871448AFULL,
    0xE9F6082B05542E4EULL, 0xEBFAFA33D7254B59ULL, 0x9255ABB50D532280ULL, 0xB9AB4CE57F2D34F3ULL,
    0x693501D628297551ULL, 0xC62C58F97DD949BFULL, 0xCD454F8F19C5126AULL, 0xBBE83F4ECC2BDECBULL,
    0xDC842B7E2819E230ULL, 0xBA89142E007503B8ULL, 0xA3BC941D0A5061CBULL, 0xE9F6760E32CD8021ULL,
    0x09C7E552BC76492FULL, 0x852F54934DA55CC9ULL, 0x8107FCCF064FCF56ULL, 0x098954D51FFF6580ULL,
    0x23B70EDB1955C4BFULL, 0xC330DE426430F69DULL, 0x4715ED43E8A45C0AULL, 0xA8D7E4DAB780A08DULL,
    0x0572B974F03CE0BBULL, 0xB57D2E985E1419C7ULL, 0xE8D9ECBE2CF3D73FULL, 0x2FE4B17170E59750ULL,
    0x11317BA87905E790ULL, 0x7FBF21EC8A1F45ECULL, 0x1725CABFCB045B00ULL, 0x964E915CD5E2B207ULL,
    0x3E2B8BCBF016D66DULL, 0xBE7444E39328A0ACULL, 0xF85B2B4FBCDE44B7ULL, 0x49353FEA39BA63B1ULL,
    0x1DD01AAFCD53486AULL, 0x1FCA8A92FD719F85ULL, 0xFC7C95D827357AFAULL, 0x18A6A990C8B35EBDULL,
    0xCCCB7005C6B9C28DULL, 0x3BDBB92C43B17F26ULL, 0xAA70B5B4F89695A2ULL, 0xE94C39A54A98307FULL,
    0xB7A0B174CFF6F36EULL, 0xD4DBA84729AF48ADULL, 0x2E18BC1AD9704A68ULL, 0x2DE0966DAF2F8B1CULL,
    0xB9C11D5B1E43A07EULL, 0x64972D68DEE33360ULL, 0x94628D38D0C20584ULL, 0xDBC0D2B6AB90A559ULL,
    0xD2733C4335C6A72FULL, 0x7E75D99D94A70F4DULL, 0x6CED1983376FA72BULL, 0x97FCAACBF030BC24ULL,
    0x7B77497B32503B12ULL, 0x8547EDDFB81CCB94ULL, 0x79999CDFF70902CBULL, 0xCFFE1939438E9B24ULL,
    0x829626E3892D95D7ULL, 0x92FAE24291F2B3F1ULL, 0x63E22C147B9C3403ULL, 0xC678B6D860284A1CULL,
    0x5873888850659AE7ULL, 0x0981DCD296A8736DULL, 0x9F65789A6509A440ULL, 0x9FF38FED72E9052FULL,
    0xE479EE5B9930578CULL, 0xE7F28ECD2D49EECDULL, 0x56C074A581EA17FEULL, 0x5544F7D774B14AEFULL,
    0x7B3F0195FC6F290FULL, 0x12153635B2C0CF57ULL, 0x7F5126DBBA5E0CA7ULL, 0x7A76956C3EAFB413ULL,
    0x3D5774A11D31AB39ULL, 0x8A1B083821F40CB4ULL, 0x7B4A38E32537DF62ULL, 0x950113646D1D6E03ULL,
    0x4DA8979A0041E8A9ULL, 0x3BC36E078F7515D7ULL, 0x5D0A12F27AD310D1ULL, 0x7F9D1A2E1EBE1327ULL,
    0xDA3A361B1C5157B1ULL, 0xDCDD7D20903D0C25ULL, 0x36833336D068F707ULL, 0xCE68341F79893389ULL,
    0xAB9090168DD05F34ULL, 0x43954B3252DC25E5ULL, 0xB438C2B67F98E5E9ULL, 0x10DCD78E3851A492ULL,
    0xDBC27AB5447822BFULL, 0x9B3CDB65F82CA382ULL, 0xB67B7896167B4C84ULL, 0xBFCED1B0048EAC50ULL,
    0xA9119B60369FFEBDULL, 0x1FFF7AC80904BF45ULL, 0xAC12FB171817EEE7ULL, 0xAF08DA9177DDA93DULL,
    0x1B0CAB936E65C744ULL, 0xB559EB1D04E5E932ULL, 0xC37B45B3F8D6F2BAULL, 0xC3A9DC228CAAC9E9ULL,
    0xF3B8B6675A6507FFULL, 0x9FC477DE4ED681DAULL, 0x67378D8ECCEF96CBULL, 0x6DD856D94D259236ULL,
    0xA319CE15B0B4DB31ULL, 0x073973751F12DD5EULL, 0x8A8E849EB32781A5ULL, 0xE1925C71285279F5ULL,
    0x74C04BF1790C0EFEULL, 0x4DDA48153C94938AULL, 0x9D266D6A1CC0542CULL, 0x7440FB816508C4FEULL,
    0x13328503DF48229FULL, 0xD6BF7BAEE43CAC40ULL, 0x4838D65F6EF6748FULL, 0x1E152328F3318DEAULL,
    0x8F8419A348F296BFULL, 0x72C8834A5957B511ULL, 0xD7A023A73260B45CULL, 0x94EBC8ABCFB56DAEULL,
    0x9FC10D0F989993E0ULL, 0xDE68A2355B93CAE6ULL, 0xA44CFE79AE538BBEULL, 0x9D1D84FCCE371425ULL,
    0x51D2B1AB2DDFB636ULL, 0x2FD7E4B9E72CD38CULL, 0x65CA5B96B7552210ULL, 0xDD69A0D8AB3B546DULL,
    0x604D51B25FBF70E2ULL, 0x73AA8A564FB7AC9EULL, 0x1A8C1E992B941148ULL, 0xAAC40A2703D9BEA0ULL,
    0x764DBEAE7FA4F3A6ULL, 0x1E99B96E70A9BE8BULL, 0x2C5E9DEB57EF4743ULL, 0x3A938FEE32D29981ULL,
    0x26E6DB8FFDF5ADFEULL, 0x469356C504EC9F9DULL, 0xC8763C5B08D1908CULL, 0x3F6C6AF859D80055ULL,
    0x7F7CC39420A3A545ULL, 0x9BFB227EBDF4C5CEULL, 0x89039D79D6FC5C5CULL, 0x8FE88B57305E2AB6ULL,
    0xA09E8C8C35AB96DEULL, 0xFA7E393983325753ULL, 0xD6B6D0ECC617C699ULL, 0xDFEA21EA9E7557E3ULL,
    0xB67C1FA481680AF8ULL, 0xCA1E3785A9E724E5ULL, 0x1CFC8BED0D681639ULL, 0xD18D8549D140CAEAULL,
    0x4ED0FE7E9DC91335ULL, 0xE4DBF0634473F5D2ULL, 0x1761F93A44D5AEFEULL, 0x53898E4C3910DA55ULL,
    0x734DE8181F6EC39AULL, 0x2680B122BAA28D97ULL, 0x298AF231C85BAFABULL, 0x7983EED3740847D5ULL,
    0x66C1A2A1A60CD889ULL, 0x9E17E49642A3E4C1ULL, 0xEDB454E7BADC0805ULL, 0x50B704CAB602C329ULL,
    0x4CC317FB9CDDD023ULL, 0x66B4835D9EAFEA22ULL, 0x219B97E26FFC81BDULL, 0x261E4E4C0A333A9DULL,
    0x1FE2CCA76517DB90ULL, 0xD7504DFA8816EDBBULL, 0xB9571FA04DC089C8ULL, 0x1DDC0325259B27DEULL,
    0xCF3F4688801EB9AAULL, 0xF4F5D05C10CAB243ULL, 0x38B6525C21A42B0EULL, 0x36F60E2BA4FA6800ULL,
    0xEB3593803173E0CEULL, 0x9C4CD6257C5A3603ULL, 0xAF0C317D32ADAA8AULL, 0x258E5A80C7204C4BULL,
    0x8B889D624D44885DULL, 0xF4D14597E660F855ULL, 0xD4347F66EC8941C3ULL, 0xE699ED85B0DFB40DULL,
    0x2472F6207C2D0484ULL, 0xC2A1E7B5B459AEB5ULL, 0xAB4F6451CC1D45ECULL, 0x63767572AE3D6174ULL,
    0xA59E0BD101731A28ULL, 0x116D0016CB948F09ULL, 0x2CF9C8CA052F6E9FULL, 0x0B090A7560A968E3ULL,
    0xABEEDDB2DDE06FF1ULL, 0x58EFC10B06A2068DULL, 0xC6E57A78FBD986E0ULL, 0x2EAB8CA63CE802D7ULL,
    0x14A195640116F336ULL, 0x7C0828DD624EC390ULL, 0xD74BBE77E6116AC7ULL, 0x804456AF10F5FB53ULL,
    0xEBE9EA2ADF4321C7ULL, 0x03219A39EE587A30ULL, 0x49787FEF17AF9924ULL, 0xA1E9300CD8520548ULL,
    0x5B45E522E4B1B4EFULL, 0xB49C3B3995091A36ULL, 0xD4490AD526F14431ULL, 0x12A8F216AF9418C2ULL,
    0x001F837CC7350524ULL, 0x1877B51E57A764D5ULL, 0xA2853B80F17F58EEULL, 0x993E1DE72D36D310ULL,
    0xB3598080CE64A656ULL, 0x252F59CF0D9F04BBULL, 0xD23C8E176D113600ULL, 0x1BDA0492E7E4586EULL,
    0x21E0BD5026C619BFULL, 0x3B097ADAF088F94EULL, 0x8D14DEDB30BE846EULL, 0xF95CFFA23AF5F6F4ULL,
    0x3871700761B3F743ULL, 0xCA672B91E9E4FA16ULL, 0x64C8E531BFF53B55ULL, 0x241260ED4AD1E87DULL,
    0x106C09B972D2E822ULL, 0x7FBA195410E5CA30ULL, 0x7884D9BC6CB569D8ULL, 0x0647DFEDCD894A29ULL,
    0x63573FF03E224774ULL, 0x4FC8E9560F91B123ULL, 0x1DB956E450275779ULL, 0xB8D91274B9E9D4FBULL,
    0xA2EBEE47E2FBFCE1ULL, 0xD9F1F30CCD97FB09ULL, 0xEFED53D75FD64E6BULL, 0x2E6D02C36017F67FULL,
    0xA9AA4D20DB084E9BULL, 0xB64BE8D8B25396C1ULL, 0x70CB6AF7C2D5BCF0ULL, 0x98F076A4F7A2322EULL,
    0xBF84470805E69B5FULL, 0x94C3251F06F90CF3ULL, 0x3E003E616A6591E9ULL, 0xB925A6CD0421AFF3ULL,
    0x61BDD1307C66E300ULL, 0xBF8D5108E27E0D48ULL, 0x240AB57A8B888B20ULL, 0xFC87614BAF287E07ULL,
    0xEF02CDD06FFDB432ULL, 0xA1082C0466DF6C0AULL, 0x8215E577001332C8ULL, 0xD39BB9C3A48DB6CFULL,
    0x2738259634305C14ULL, 0x61CF4F94C97DF93DULL, 0x1B6BACA2AE4E125BULL, 0x758F450C88572E0BULL,
    0x959F587D507A8359ULL, 0xB063E962E045F54DULL, 0x60E8ED72C0DFF5D1ULL, 0x7B64978555326F9FULL,
    0xFD080D236DA814BAULL, 0x8C90FD9B083F4558ULL, 0x106F72FE81E2C590ULL, 0x7976033A39F7D952ULL,
    0xA4EC0132764CA04BULL, 0x733EA705FAE4FA77ULL, 0xB4D8F77BC3E56167ULL, 0x9E21F4F903B33FD9ULL,
    0x9D765E419FB69F6DULL, 0xD30C088BA61EA5EFULL, 0x5D94337FBFAF7F5BULL, 0x1A4E4822EB4D7A59ULL,
    0x6FFE73E81B637FB3ULL, 0xDDF957BC36D8B9CAULL, 0x64D0E29EEA8838B3ULL, 0x08DD9BDFD96B9F63ULL,
    0x087E79E5A57D1D13ULL, 0xE328E230E3E2B3FBULL, 0x1C2559E30F0946BEULL, 0x720BF5F26F4D2EAAULL,
    0xB0774D261CC609DBULL, 0x443F64EC5A371195ULL, 0x4112CF68649A260EULL, 0xD813F2FAB7F5C5CAULL,
    0x660D3257380841EEULL, 0x59AC2C7873F910A3ULL, 0xE846963877671A17ULL, 0x93B633ABFA3469F8ULL,
    0xC0C0F5A60EF4CDCFULL, 0xCAF21ECD4377B28CULL, 0x57277707199B8175ULL, 0x506C11B9D90E8B1DULL,
    0xD83CC2687A19255FULL, 0x4A29C6465A314CD1ULL, 0xED2DF21216235097ULL, 0xB5635C95FF7296E2ULL,
    0x22AF003AB672E811ULL, 0x52E762596BF68235ULL, 0x9AEBA33AC6ECC6B0ULL, 0x944F6DE09134DFB6ULL,
    0x6C47BEC883A7DE39ULL, 0x6AD047C430A12104ULL, 0xA5B1CFDBA0AB4067ULL, 0x7C45D833AFF07862ULL,
    0x5092EF950A16DA0BULL, 0x9338E69C052B8E7BULL, 0x455A4B4CFE30E3F5ULL, 0x6B02E63195AD0CF8ULL,
    0x6B17B224BAD6BF27ULL, 0xD1E0CCD25BB9C169ULL, 0xDE0C89A556B9AE70ULL, 0x50065E535A213CF6ULL,
    0x9C1169FA2777B874ULL, 0x78EDEFD694AF1EEDULL, 0x6DC93D9526A50E68ULL, 0xEE97F453F06791EDULL,
    0x32AB0EDB696703D3ULL, 0x3A6853C7E70757A7ULL, 0x31865CED6120F37DULL, 0x67FEF95D92607890ULL,
    0x1F2B1D1F15F6DC9CULL, 0xB69E38A8965C6B65ULL, 0xAA9119FF184CCCF4ULL, 0xF43C732873F24C13ULL,
    0xFB4A3D794A9A80D2ULL, 0x3550C2321FD6109CULL, 0x371F77E76BB8417EULL, 0x6BFA9AAE5EC05779ULL,
    0xCD04F3FF001A4778ULL, 0xE3273522064480CAULL, 0x9F91508BFFCFC14AULL, 0x049A7F41061A9E60ULL,
    0xFCB6BE43A9F2FE9BULL, 0x08DE8A1C7797DA9BULL, 0x8F9887E6078735A1ULL, 0xB5B4071DBFC73A66ULL,
    0x230E343DFBA08D33ULL, 0x43ED7F5A0FAE657DULL, 0x3A88A0FBBCB05C63ULL, 0x21874B8B4D2DBC4FULL,
    0x1BDEA12E35F6A8C9ULL, 0x53C065C6C8E63528ULL, 0xE34A1D250E7A8D6BULL, 0xD6B04D3B7651DD7EULL,
    0x5E90277E7CB39E2DULL, 0x2C046F22062DC67DULL, 0xB10BB459132D0A26ULL, 0x3FA9DDFB67E2F199ULL,
    0x0E09B88E1914F7AFULL, 0x10E8B35AF3EEAB37ULL, 0x9EEDECA8E272B933ULL, 0xD4C718BC4AE8AE5FULL,
    0x81536D601170FC20ULL, 0x91B534F885818A06ULL, 0xEC8177F83F900978ULL, 0x190E714FADA5156EULL,
    0xB592BF39B0364963ULL, 0x89C350C893AE7DC1ULL, 0xAC042E70F8B383F2ULL, 0xB49B52E587A1EE60ULL,
    0xFB152FE3FF26DA89ULL, 0x3E666E6F69AE2C15ULL, 0x3B544EBE544C19F9ULL, 0xE805A1E290CF2456ULL,
    0x24B33C9D7ED25117ULL, 0xE74733427B72F0C1ULL, 0x0A804D18B7097475ULL, 0x57E3306D881EDB4FULL,
    0x4AE7D6A36EB5DBCBULL, 0x2D8D5432157064C8ULL, 0xD1E649DE1E7F268BULL, 0x8A328A1CEDFE552CULL,
    0x07A3AEC79624C7DAULL, 0x84547DDC3E203C94ULL, 0x990A98FD5071D263ULL, 0x1A4FF12616EEFC89ULL,
    0xF6F7FD1431714200ULL, 0x30C05B1BA332F41CULL, 0x8D2636B81555A786ULL, 0x46C9FEB55D120902ULL,
    0xCCEC0A73B49C9921ULL, 0x4E9D2827355FC492ULL, 0x19EBB029435DCB0FULL, 0x4659D2B743848A2CULL,
    0x963EF2C96B33BE31ULL, 0x74F85198B05A2E7DULL, 0x5A0F544DD2B1FB18ULL, 0x03727073C2E134B1ULL,
    0xC7F6AA2DE59AEA61ULL, 0x352787BAA0D7C22FULL, 0x9853EAB63B5E0B35ULL, 0xABBDCDD7ED5C0860ULL,
    0xCF05DAF5AC8D77B0ULL, 0x49CAD48CEBF4A71EULL, 0x7A4C10EC2158C4A6ULL, 0xD9E92AA246BF719EULL,
    0x13AE978D09FE5557ULL, 0x730499AF921549FFULL, 0x4E4B705B92903BA4ULL, 0xFF577222C14F0A3AULL,
    0x55B6344CF97AAFAEULL, 0xB862225B055B6960ULL, 0xCAC09AFBDDD2CDB4ULL, 0xDAF8E9829FE96B5FULL,
    0xB5FDFC5D3132C498ULL, 0x310CB380DB6F7503ULL, 0xE87FBB46217A360EULL, 0x2102AE466EBB1148ULL,
    0xF8549E1A3AA5E00DULL, 0x07A69AFDCC42261AULL, 0xC4C118BFE78FEAAEULL, 0xF9F4892ED96BD438ULL,
    0x1AF3DBE25D8F45DAULL, 0xF5B4B0B0D2DEEEB4ULL, 0x962ACEEFA82E1C84ULL, 0x046E3ECAAF453CE9ULL,
    0xF05D129681949A4CULL, 0x964781CE734B3C84ULL, 0x9C2ED44081CE5FBDULL, 0x522E23F3925E319EULL,
    0x177E00F9FC32F791ULL, 0x2BC60A63A6F3B3F2ULL, 0x222BBFAE61725606ULL, 0x486289DDCC3D6780ULL,
    0x7DC7785B8EFDFC80ULL, 0x8AF38731C02BA980ULL, 0x1FAB64EA29A2DDF7ULL, 0xE4D9429322CD065AULL,
    0x9DA058C67844F20CULL, 0x24C0E332B70019B0ULL, 0x233003B5A6CFE6ADULL, 0xD586BD01C5C217F6ULL,
    0x5E5637885F29BC2BULL, 0x7EBA726D8C94094BULL, 0x0A56A5F0BFE39272ULL, 0xD79476A84EE20D06ULL,
    0x9E4C1269BAA4BF37ULL, 0x17EFEE45B0DEE640ULL, 0x1D95B0A5FCF90BC6ULL, 0x93CBE0B699C2585DULL,
    0x65FA4F227A2B6D79ULL, 0xD5F9E858292504D5ULL, 0xC2B5A03F71471A6FULL, 0x59300222B4561E00ULL,
    0xCE2F8642CA0712DCULL, 0x7CA9723FBB2E8988ULL, 0x2785338347F2BA08ULL, 0xC61BB3A141E50E8CULL,
    0x150F361DAB9DEC26ULL, 0x9F6A419D382595F4ULL, 0x64A53DC924FE7AC9ULL, 0x142DE49FFF7A7C3DULL,
    0x0C335248857FA9E7ULL, 0x0A9C32D5EAE45305ULL, 0xE6C42178C4BBB92EULL, 0x71F1CE2490D20B07ULL,
    0xF1BCC3D275AFE51AULL, 0xE728E8C83C334074ULL, 0x96FBF83A12884624ULL, 0x81A1549FD6573DA5ULL,
    0x5FA7867CAF35E149ULL, 0x56986E2EF3ED091BULL, 0x917F1DD5F8886C61ULL, 0xD20D8C88C8FFE65FULL,
    0x31D71DCE64B2C310ULL, 0xF165B587DF898190ULL, 0xA57E6339DD2CF3A0ULL, 0x1EF6E6DBB1961EC9ULL,
    0x70CC73D90BC26E24ULL, 0xE21A6B35DF0C3AD7ULL, 0x003A93D8B2806962ULL, 0x1C99DED33CB890A1ULL,
    0xCF3145DE0ADD4289ULL, 0xD0E4427A5514FB72ULL, 0x77C621CC9FB3A483ULL, 0x67A34DAC4356550BULL,
    0xF8D626AAAF278509ULL,
};

static bool   optOwnBook  = true;
static int    bookMaxPly  = 24;
static bool   optBookBest = true;              // true = Best (default), false = Weighted
static string bookPath    = "<embedded>";
static const unsigned char* bookData = nullptr;
static size_t bookN = 0;                       // number of 16-byte entries
static vector<unsigned char> bookOwned;
static bool   bookTried = false;
static U64    bookRng = 0x1234567ULL;
static string bookMsg;

static void bookLoad() {
    bookTried = true;
    bookData = nullptr; bookN = 0; bookOwned.clear();
    if (isEmbeddedName(bookPath)) {
#ifndef K7_NO_EMBED
        bookData = k7EmbBook_data;
        bookN = (size_t)(k7EmbBook_end - k7EmbBook_data) / 16;
        bookMsg = "info string Book: <embedded> (" K7_BOOK_FILE ", " + to_string(bookN) + " entries)";
#else
        bookMsg = "info string Book: this build has no embedded book";
#endif
    } else {
        if (!readFile(bookPath, bookOwned) || bookOwned.size() < 16) {
            bookOwned.clear();
            bookMsg = "info string Book: cannot open " + bookPath;
            return;
        }
        bookData = bookOwned.data();
        bookN = bookOwned.size() / 16;
        bookMsg = "info string Book: " + bookPath + " (" + to_string(bookN) + " entries)";
    }
}

static U64 rdBE(const unsigned char* p, int n) {
    U64 v = 0;
    for (int i = 0; i < n; i++) v = (v << 8) | p[i];
    return v;
}

// Polyglot key of a position (independent of the engine's own Zobrist keys)
static U64 polyKey(const Pos &p) {
    U64 k = 0, occ = p.all;
    while (occ) {
        int s = poplsb(occ), pc = p.sq[s];
        int kind = 2 * (pc % 6) + (pc / 6 == BLACK ? 0 : 1);
        k ^= polyRandom[64 * kind + s];
    }
    if (p.castle & 1) k ^= polyRandom[768];
    if (p.castle & 2) k ^= polyRandom[769];
    if (p.castle & 4) k ^= polyRandom[770];
    if (p.castle & 8) k ^= polyRandom[771];
    if (p.ep != 64) k ^= polyRandom[772 + (p.ep & 7)];     // CLPext keeps ep only if a pawn can take
    if (p.side == WHITE) k ^= polyRandom[780];
    return k;
}

static inline U64 bookRand() { bookRng ^= bookRng << 13; bookRng ^= bookRng >> 7; bookRng ^= bookRng << 17; return bookRng; }

// A legal book move for this position, or 0
static Move bookProbe(const Pos &p) {
    if (!bookData || !bookN) return 0;
    U64 key = polyKey(p);
    size_t lo = 0, hi = bookN;
    while (lo < hi) {                              // first entry with this key
        size_t mid = (lo + hi) / 2;
        if (rdBE(bookData + mid * 16, 8) < key) lo = mid + 1; else hi = mid;
    }
    MoveList ml; genMoves(p, ml, false);
    Move cand[64]; unsigned wts[64]; int nc = 0; U64 total = 0;
    for (size_t i = lo; i < bookN && nc < 64; i++) {
        const unsigned char* e = bookData + i * 16;
        if (rdBE(e, 8) != key) break;
        unsigned m16 = (unsigned)rdBE(e + 8, 2), w = (unsigned)rdBE(e + 10, 2);
        int tf = m16 & 7, tr = (m16 >> 3) & 7, ff = (m16 >> 6) & 7, fr = (m16 >> 9) & 7, pr = (m16 >> 12) & 7;
        int from = fr * 8 + ff, to = tr * 8 + tf;
        if (p.sq[from] != EMPTY && ptype(p.sq[from]) == KING) {   // Polyglot castling = king takes own rook
            if (from == 4 && to == 7) to = 6;
            else if (from == 4 && to == 0) to = 2;
            else if (from == 60 && to == 63) to = 62;
            else if (from == 60 && to == 56) to = 58;
        }
        for (int j = 0; j < ml.n; j++) {
            Move m = ml.m[j];
            if (mFrom(m) != from || mTo(m) != to) continue;
            if (isPromo(m) ? (promoType(m) - KNIGHT + 1 != pr) : (pr != 0)) continue;
            Pos c;
            if (!makeMove(p, m, c)) break;
            cand[nc] = m; wts[nc] = w; total += w; nc++;
            break;
        }
    }
    if (!nc) return 0;
    if (total == 0) return cand[bookRand() % (U64)nc];   // no weights: pick any
    if (optBookBest) {
        int bi = 0;
        for (int j = 1; j < nc; j++) if (wts[j] > wts[bi]) bi = j;
        return cand[bi];
    }
    U64 r = bookRand() % total, acc = 0;
    for (int j = 0; j < nc; j++) { acc += wts[j]; if (r < acc) return cand[j]; }
    return cand[nc - 1];
}

// =====================================================================
//  weights.ini -- tuned search values, read at startup (current folder,
//  then the exe's folder). Paste the tuner output straight in:
//      setoption name S_LmrDiv value 219
//      S_LmrDiv = 219
//      LmrDiv 219                 (the S_ prefix is optional)
//  Lines starting with # or ; are comments. UCI option WeightsFile loads
//  another file; <none> = built-in values. Every load starts from the
//  built-in values.
// =====================================================================
static string exeDir;
static string weightsPath = "weights.ini";
static string weightsMsg;

static bool ieq(const string &a, const string &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    return true;
}
static string trimStr(const string &s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == string::npos ? string() : s.substr(a, b - a + 1);
}
static string path_join(const string &dir, const string &name) {
    if (dir.empty() || dir == ".") return name;
    char last = dir.back();
    return dir + ((last == '/' || last == '\\') ? "" : "/") + name;
}

// set one search value by name ("S_Name" or "Name"); false if unknown
static bool setSearchParam(const string &nameIn, const string &value) {
    string name = nameIn;
    if (name.size() > 2 && (name[0] == 'S' || name[0] == 's') && name[1] == '_') name = name.substr(2);
    for (int i = 0; i < NUM_SP; i++)
        if (ieq(name, SPDEF[i].name)) {
            SPV[i] = max(SPDEF[i].lo, min(SPDEF[i].hi, atoi(value.c_str())));
            if (i == SP_LmrBase || i == SP_LmrDiv) initLmr();
            return true;
        }
    return false;
}

static void weightsLoad(const string &path) {
    for (int i = 0; i < NUM_SP; i++) SPV[i] = SPDEF[i].def;
    initLmr();
    if (path.empty() || ieq(path, "<none>") || ieq(path, "<empty>")) { weightsMsg = "info string Weights: built-in values"; return; }
    string full = path, txt;
    vector<unsigned char> raw;
    bool ok = readFile(full, raw);
    if (!ok && !exeDir.empty() && path.find_first_of("/\\:") == string::npos) { full = path_join(exeDir, path); ok = readFile(full, raw); }
    if (!ok) { weightsMsg = "info string Weights: " + path + " not found, built-in values"; return; }
    txt.assign(raw.begin(), raw.end());
    istringstream ss(txt);
    string line, unknown;
    int applied = 0, bad = 0;
    while (getline(ss, line)) {
        line = trimStr(line);
        if (line.empty() || line[0] == '#' || line[0] == ';' || line[0] == '[') continue;
        string name, value;
        if (line.rfind("setoption name ", 0) == 0) {
            size_t v = line.find(" value ");
            if (v == string::npos) { bad++; continue; }
            name = trimStr(line.substr(15, v - 15));
            value = trimStr(line.substr(v + 7));
        } else {
            size_t e = line.find_first_of("= \t");
            if (e == string::npos) { bad++; continue; }
            name = line.substr(0, e);
            size_t v = line.find_first_not_of("= \t", e);
            value = v == string::npos ? "" : trimStr(line.substr(v));
        }
        if (name.empty() || value.empty()) { bad++; continue; }
        if (setSearchParam(name, value)) applied++;
        else { bad++; if (unknown.size() < 250) unknown += (unknown.empty() ? "" : ", ") + name; }
    }
    weightsMsg = "info string Weights: " + to_string(applied) + " values from " + full;
    if (bad) weightsMsg += " -- ignored: " + (unknown.empty() ? string("bad lines") : unknown);
}

// =====================================================================
//  UCI
// =====================================================================
Pos rootPos;
int hashMB = 64;
int moveOverhead = 30;
thread searchThread;

static void clearPawnTablesAll() { for (ThreadData *t : threads) memset(t->pawnTab, 0, sizeof(t->pawnTab)); }

// load the net named in nnPath; afterwards everything that remembers evals is stale
static void netLoad() {
    nnLoadAny(nnPath);
    if (!nnLoaded) nnMsg += "\ninfo string NO NET LOADED -- using fallback handcrafted eval (CLPext 0.5)";
    for (ThreadData *t : threads) t->accAlloc();
    evalCacheClear();
    ttClear();
}

static Move parseMove(const Pos &p, const string &s) {
    MoveList ml; genMoves(p, ml, false);
    for (int i = 0; i < ml.n; i++) if (moveStr(ml.m[i]) == s) return ml.m[i];
    return 0;
}
static void stopSearch() {
    stopFlag = true; infiniteMode = false;
    if (searchThread.joinable()) searchThread.join();
}

// static eval of a lone position (not during a search): thread 0, fresh accumulators, no cache
static int staticEval(const Pos &p) {
    ThreadData &t = *threads[0];
    accRoot(t, p);
    bool c = useEvalCache; useEvalCache = false;
    int s = evaluate(t, p, 0);
    useEvalCache = c;
    return s;
}
static void printEval(const Pos &p) {
    int s = staticEval(p);
    int hce = evalCore<false>(p, nullptr, nullptr);
    hce = (p.side == WHITE ? hce : -hce) + TP[W_Tempo];
    if (nnLoaded) {
        ThreadData &t = *threads[0];
        int raw = nnOutput(t.accAt(0, p.side), t.accAt(0, p.side ^ 1));
        printf("eval %d (side to move)  net %d  handcrafted %d%s\n", s, raw, hce, useFifty && p.half ? "  (50-move fade applied)" : "");
    } else
        printf("eval %d (side to move, handcrafted fallback - no net loaded)\n", s);
}
static void printBoard(const Pos &p) {
    for (int r = 7; r >= 0; r--) {
        for (int f = 0; f < 8; f++) { int pc = p.sq[r * 8 + f]; printf(" %c", pc == EMPTY ? '.' : PIECE_CH[pc]); }
        printf("\n");
    }
    printf("side %s  key %016llx  eval %d\n", p.side ? "black" : "white", (unsigned long long)p.key, staticEval(p));
}

static const char *BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1BBPPP/R2QK2R w KQ - 0 9",
    "2r3k1/pp3ppp/2n1b3/3pP3/3P4/P1N2N2/1P3PPP/R5K1 w - - 0 20",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "8/8/4k3/3p4/3P4/4K3/8/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "3r1rk1/p4ppp/1pq1pn2/2p5/2P5/1P2P1P1/P2Q1PBP/2RR2K1 b - - 0 18",
    "8/5pk1/6p1/1p5p/1P3P1P/6P1/5K2/8 w - - 0 40",
};

static void bench(int depth) {
    U64 total = 0;
    auto t0 = chrono::steady_clock::now();
    ttClear(); evalCacheClear();
    for (ThreadData *t : threads) t->clearAll();
    for (const char *f : BENCH_FENS) {
        Pos p; setFen(p, f);
        gameLen = 0; gameKeys[0] = p.key;
        stopFlag = false; timeLimited = false; nodeLimit = 0; maxDepthLimit = depth; infiniteMode = false;
        startTime = chrono::steady_clock::now();
        searchPosition(p, false);
        total += totalNodes();
    }
    long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
    printf("bench depth %d: %llu nodes %lld ms %llu nps  [%s, %s]\n", depth, (unsigned long long)total, ms,
           (unsigned long long)(total * 1000 / (ms > 0 ? ms : 1)), BUILD_TAG, nnLoaded ? "net" : "handcrafted");
    maxDepthLimit = MAXPLY - 4;
}

static const char *TF(bool b) { return b ? "true" : "false"; }
static bool isTrue(const string &v) { return ieq(v, "true") || v == "1" || ieq(v, "on"); }

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    initAttacks(); initZobrist(); params_reset();
    for (int i = 0; i < NUM_SP; i++) SPV[i] = SPDEF[i].def;
    initLmr();
    for (int i = 0; i < 64; i++) castleMask[i] = 15;
    castleMask[0] = 15 & ~2; castleMask[7] = 15 & ~1; castleMask[4] = 15 & ~3;
    castleMask[56] = 15 & ~8; castleMask[63] = 15 & ~4; castleMask[60] = 15 & ~12;
    ttResize(hashMB);
    setThreads(1);
    {
        string a0 = argc > 0 ? string(argv[0]) : string();
        size_t sl = a0.find_last_of("/\\");
        if (sl != string::npos) exeDir = a0.substr(0, sl);
    }
    bookRng ^= (U64)time(NULL) * 0x9E3779B97F4A7C15ULL;
    if (!bookRng) bookRng = 1;
    netLoad();
    weightsLoad(weightsPath);
    setFen(rootPos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    gameLen = 0; gameKeys[0] = rootPos.key;

    if (argc > 1 && string(argv[1]) == "bench") { bench(argc > 2 ? atoi(argv[2]) : 12); return 0; }

    bool startMsgs = false;
    auto showStartMsgs = [&]() {
        if (startMsgs) return;
        startMsgs = true;
        printf("info string %s build: %s\n%s\n%s\n", ENGINE_NAME, BUILD_TAG, nnMsg.c_str(), weightsMsg.c_str());
    };

    string line;
    while (getline(cin, line)) {
        istringstream ss(line);
        string cmd; ss >> cmd;
        if (cmd == "uci") {
            printf("id name %s\nid author %s\n", ENGINE_NAME, ENGINE_AUTHOR);
            printf("option name Hash type spin default 64 min 1 max 4096\n");
            printf("option name Threads type spin default 1 min 1 max 64\n");
            printf("option name Move Overhead type spin default 30 min 0 max 2000\n");
            printf("option name NetFile type string default <embedded>\n");
            printf("option name OwnBook type check default %s\n", TF(optOwnBook));
            printf("option name BookFile type string default <embedded>\n");
            printf("option name BookMaxPly type spin default %d min 0 max 200\n", bookMaxPly);
            printf("option name BookPick type combo default %s var Best var Weighted\n", optBookBest ? "Best" : "Weighted");
            printf("option name EvalCache type check default %s\n", TF(useEvalCache));
            printf("option name EndgameScale type check default %s\n", TF(useEgScale));
            printf("option name Fifty type check default %s\n", TF(useFifty));
            printf("option name SingularExtensions type check default %s\n", TF(useSingular));
            printf("option name WeightsFile type string default weights.ini\n");
            for (int i = 0; i < NUM_SP; i++)
                printf("option name S_%s type spin default %d min %d max %d\n", SPDEF[i].name, SPV[i], SPDEF[i].lo, SPDEF[i].hi);
            printf("uciok\n");
            showStartMsgs();
        } else if (cmd == "isready") { showStartMsgs(); printf("readyok\n"); }
        else if (cmd == "setoption") {
            string tok, name, value; bool inName = false, inVal = false;
            while (ss >> tok) {
                if (tok == "name") { inName = true; inVal = false; continue; }
                if (tok == "value") { inVal = true; inName = false; continue; }
                if (inName) name += (name.empty() ? "" : " ") + tok;
                else if (inVal) value += (value.empty() ? "" : " ") + tok;
            }
            stopSearch();
            if (ieq(name, "Hash")) { hashMB = max(1, min(4096, atoi(value.c_str()))); ttResize(hashMB); }
            else if (ieq(name, "Threads")) setThreads(atoi(value.c_str()));
            else if (ieq(name, "Move Overhead")) moveOverhead = max(0, min(2000, atoi(value.c_str())));
            else if (ieq(name, "NetFile")) {
                if (!value.empty() && value != "<empty>") {
                    nnPath = value;
                    netLoad(); clearPawnTablesAll();
                    printf("%s\n", nnMsg.c_str());
                }
            }
            else if (ieq(name, "OwnBook")) optOwnBook = isTrue(value);
            else if (ieq(name, "BookFile")) { bookPath = value.empty() ? "<embedded>" : value; bookLoad(); printf("%s\n", bookMsg.c_str()); }
            else if (ieq(name, "BookMaxPly")) bookMaxPly = max(0, min(200, atoi(value.c_str())));
            else if (ieq(name, "BookPick")) optBookBest = ieq(value, "Best");
            else if (ieq(name, "EvalCache")) { useEvalCache = isTrue(value); evalCacheClear(); }
            else if (ieq(name, "EndgameScale")) { useEgScale = isTrue(value); evalCacheClear(); }
            else if (ieq(name, "Fifty")) useFifty = isTrue(value);
            else if (ieq(name, "SingularExtensions")) useSingular = isTrue(value);
            else if (ieq(name, "WeightsFile")) {
                weightsPath = value.empty() ? "<none>" : value;
                weightsLoad(weightsPath);
                printf("%s\n", weightsMsg.c_str());
            }
            else setSearchParam(name, value);
        } else if (cmd == "ucinewgame") {
            stopSearch(); ttClear(); evalCacheClear();
            for (ThreadData *t : threads) t->clearAll();
        } else if (cmd == "position") {
            stopSearch();
            string tok; ss >> tok;
            string fen;
            if (tok == "startpos") { fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; ss >> tok; }
            else if (tok == "fen") { while (ss >> tok && tok != "moves") fen += tok + " "; }
            setFen(rootPos, fen);
            gameLen = 0; gameKeys[0] = rootPos.key;
            if (tok == "moves") {
                while (ss >> tok) {
                    Move m = parseMove(rootPos, tok);
                    if (!m) break;
                    Pos n;
                    if (!makeMove(rootPos, m, n)) break;
                    rootPos = n;
                    if (gameLen < 1000) gameLen++;
                    gameKeys[gameLen] = rootPos.key;
                }
            }
        } else if (cmd == "go") {
            stopSearch();
            long long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1; int mtg = 0, depth = 0; U64 nl = 0;
            bool inf = false;
            string tok;
            while (ss >> tok) {
                if (tok == "wtime") ss >> wtime; else if (tok == "btime") ss >> btime;
                else if (tok == "winc") ss >> winc; else if (tok == "binc") ss >> binc;
                else if (tok == "movestogo") ss >> mtg; else if (tok == "movetime") ss >> movetime;
                else if (tok == "depth") ss >> depth; else if (tok == "nodes") ss >> nl;
                else if (tok == "infinite" || tok == "ponder") inf = true;
            }
            // opening book first (never in "go infinite" / ponder = analysis)
            if (optOwnBook && !inf && gameLen < bookMaxPly) {
                if (!bookTried) { bookLoad(); printf("%s\n", bookMsg.c_str()); }
                Move bm = bookProbe(rootPos);
                if (bm) {
                    printf("info string book move %s\nbestmove %s\n", moveStr(bm).c_str(), moveStr(bm).c_str());
                    continue;
                }
            }
            startTime = chrono::steady_clock::now();
            stopFlag = false; timeLimited = false; fixedMoveTime = movetime > 0; nodeLimit = nl; infiniteMode = inf;
            maxDepthLimit = depth > 0 ? min(depth, MAXPLY - 4) : MAXPLY - 4;
            long long t = rootPos.side == WHITE ? wtime : btime, inc = rootPos.side == WHITE ? winc : binc;
            if (movetime > 0) {
                timeLimited = true; softLimit = hardLimit = max(1LL, movetime - moveOverhead);
            } else if (t >= 0 && !inf) {
                timeLimited = true;
                long long avail = max(1LL, t - moveOverhead);
                int moves = mtg > 0 ? min(mtg, 40) : 25;
                long long opt = avail / moves + inc * 3 / 4;
                softLimit = min(opt, avail / 2);
                hardLimit = min(opt * 3, avail * 6 / 10);
                if (softLimit < 1) softLimit = 1;
                if (hardLimit < softLimit) hardLimit = softLimit;
            }
            Pos rp = rootPos;
            searchThread = thread([rp]() {
                Move bm = searchPosition(rp, true);
                printf("bestmove %s\n", moveStr(bm).c_str()); fflush(stdout);
            });
        } else if (cmd == "stop") stopSearch();
        else if (cmd == "ponderhit") { infiniteMode = false; }
        else if (cmd == "quit") { stopSearch(); break; }
        else if (cmd == "perft") {
            int d = 5; ss >> d;
            stopSearch();
            auto t0 = chrono::steady_clock::now();
            U64 n = perft(rootPos, d);
            long long ms = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
            printf("perft %d: %llu  (%lld ms)\n", d, (unsigned long long)n, ms);
        } else if (cmd == "bench") { int d = 12; ss >> d; stopSearch(); bench(d); }
        else if (cmd == "eval") { stopSearch(); printEval(rootPos); }
        else if (cmd == "d") { stopSearch(); printBoard(rootPos); }
    }
    stopSearch();
    return 0;
}
