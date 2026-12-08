# ChesslabNNet10

<p align="center">
  <img src="ChesslabNnet10.png" alt="ChesslabNNet10" width="700">
</p>

**A single-file UCI chess engine by K7 ChessLab: NNUE evaluation on a bitboard search.**

ChesslabNNet10 combines the search of **CLPext 0.5** (K7's PEXT-bitboard engine) with **K7NN**, K7's own neural network evaluation, trained on 700 million positions. It is one C++ file, builds with a single g++ command, and has the net and an opening book built into the exe.

| Test | Rating | Games |
|---|---|---|
| 1 core | **3441** ±20 | 575 |
| 4 cores | **3491** ±21 | 311 |

Ratings are from gauntlets against Stockfish anchors (see [Strength](#strength)).

---

## Downloads: which exe?

There are three builds of the same engine. Pick the fastest one your CPU supports:

| Exe | CPU | Notes | 1-core rating |
|---|---|---|---|
| `ChesslabNNet10_bmi2.exe` | Intel Haswell (2013) or newer, AMD Ryzen 5000 (Zen 3) or newer | Fastest: PEXT + AVX2 | 3441 |
| `ChesslabNNet10_avx2.exe` | AMD Ryzen 1000–3000 (Zen 1 / Zen 2) | PEXT is very slow on these CPUs, so this build uses ray attacks + AVX2 | 3430 |
| `ChesslabNNet10_x86-64.exe` | Any 64-bit CPU | Slowest, runs everywhere | 3357 |

All three play the same moves at the same depth; only the speed differs. If the bmi2 exe crashes right away, your CPU doesn't support it: use avx2 or x86-64.

---

## Strength

Tested with CLEloFinder: gauntlets against Stockfish versions at fixed anchor ratings. Results are from ChesslabNNet10's side (wins / draws / losses).

### 1 core: 3441 ±20 (575 games)

| Opponent | Anchor rating | NNet10 W / D / L |
|---|---|---|
| Stockfish 9 | 3422 | +39 =79 −26 |
| Stockfish 8 | 3358 | +36 =92 −17 |
| ChesslabNNet9b | 3340 | +60 =72 −11 |
| Stockfish 7 | 3302 | +69 =61 −13 |

### The three builds compared (1 core)

All three builds were tested on the same PC (Intel i9-9900K), so the only difference between them is speed.

| Build | Rating | Games | vs bmi2 |
|---|---|---|---|
| bmi2 (PEXT + AVX2) | **3441** ±20 | 575 | n/a |
| avx2 (ray attacks + AVX2) | **3430** ±18 | 509 | −11 |
| x86-64 (ray attacks, no AVX2) | **3357** ±19 | 505 | −84 |

The avx2 build loses only a little: in an NNUE engine most of the time goes into the net, not attack generation. The x86-64 build is much slower because the net runs without AVX2.
The avx2 and x86-64 builds played the same anchors (Stockfish 7, 8, 9 and 10).

### 4 cores: 3491 ±21 (311 games)

| Opponent | Anchor rating | NNet10 W / D / L |
|---|---|---|
| Stockfish 11 | 3494 | +15 =49 −13 |
| Stockfish 10 | 3443 | +24 =46 −8 |
| Stockfish 9 | 3422 | +22 =51 −5 |
| Stockfish 8 | 3358 | +22 =53 −3 |

Rating lists such as CEDR and CCRL use their own scales, so their numbers can differ from these.

---

## What's inside

**Search** (from CLPext 0.5)
- PEXT bitboards (plain ray attacks in the non-bmi2 builds)
- Fail-soft principal variation search with aspiration windows
- Singular extensions (+1, +2, and −1 when the TT move is not singular)
- Null move with verification, ProbCut, razoring, reverse futility pruning
- Late move reductions and pruning, futility pruning, history pruning, SEE pruning
- History, killer, counter-move, 4-ply continuation and pawn-structure history
- Correction history (pawn structure)
- 4-way lockless transposition table that also stores the static eval
- Lazy SMP (up to 64 threads)
- Time management based on best-move stability, node share and score drops

**Evaluation**
- K7NN net: 768 → 896×2 → 1 (SCReLU), trained on 700M positions
- AVX2 code for the accumulator updates and the output layer, giving exactly the same results as the plain code
- Accumulators are updated incrementally, and only when a position really needs an eval
- Endgame knowledge on top of the net: drawish opposite-colored bishops, rook endings, KRP vs KR, wrong rook pawn, mop-up against a bare king, KBN mate
- If no net is loaded, it plays on CLPext 0.5's handcrafted eval and says so

**Other**
- Built-in net and Polyglot opening book (no extra files needed)
- `weights.ini` for tuned search values
- Eval cache

---

## UCI options

| Option | Default | What it does |
|---|---|---|
| Hash | 64 | Transposition table size in MB (1–4096) |
| Threads | 1 | Search threads (1–64) |
| Move Overhead | 30 | Milliseconds kept in reserve per move |
| NetFile | `<embedded>` | Net to use: `<embedded>` or a path to a K7NN .bin file |
| OwnBook | true | Play from the opening book |
| BookFile | `<embedded>` | Book to use: `<embedded>` or a path to a Polyglot .bin file |
| BookMaxPly | 24 | Use the book only for this many plies |
| BookPick | Best | `Best` = highest-weighted move, `Weighted` = random by weight |
| EvalCache | true | Cache evals between searches |
| EndgameScale | true | Endgame knowledge on top of the net |
| Fifty | true | Scale the eval toward a draw as the 50-move counter rises |
| SingularExtensions | true | Turn singular extensions on or off |
| WeightsFile | `weights.ini` | File with search values to load |
| S_* | | 33 search values (pruning margins, reductions, time management), for SPSA tuning |

**For engine-vs-engine testing, set OwnBook to false** so the engine plays the test openings, not its own book.

---

## weights.ini

At start-up the engine looks for `weights.ini` in the folder it's started from, then next to the exe. Each line sets one search value. Any of these formats works:

```
setoption name S_RfpMargin value 77
S_RfpMargin = 77
RfpMargin 77
```

Lines starting with `#` or `;` are ignored. The engine reports what it loaded:

```
info string Weights: 33 values from weights.ini
```

Without a `weights.ini`, the built-in values are used.

---

## Building

You need g++ (MSYS2 MinGW64 on Windows). Put these files in one folder:

- `ChesslabNNet10.cpp`
- `k7net.bin` (the net; it gets built into the exe)
- `k7Opennings.bin` (the opening book; also built in)

Then run `build_NNet10.bat`, or build each version yourself:

```
g++ -O3 -march=haswell -static -pthread -Wa,-muse-unaligned-vector-move ChesslabNNet10.cpp -o ChesslabNNet10_bmi2.exe
g++ -O3 -march=haswell -DNO_PEXT -static -pthread -Wa,-muse-unaligned-vector-move ChesslabNNet10.cpp -o ChesslabNNet10_avx2.exe
g++ -O3 -march=x86-64 -mtune=generic -DNO_PEXT -static -pthread ChesslabNNet10.cpp -o ChesslabNNet10_x86-64.exe
```

- `-Wa,-muse-unaligned-vector-move` avoids a crash with MinGW gcc and AVX code (GCC bug 54412). Clang doesn't need it.
- `-DK7_NO_EMBED` builds without the net and book inside; then set NetFile and BookFile yourself.

**Check the build:** run the exe and type `perft 5`. It must print **4865609**. `bench 13` must give the same node count in all three builds.

Console commands: `perft <depth>`, `bench [depth]`, `eval`, `d`. From the command line: `ChesslabNNet10_bmi2.exe bench 13`.

---

## History

| Version | Search | Eval | Rating |
|---|---|---|---|
| ChesslabNNet9 | 10x12 mailbox | K7NN 768 | 3340 (1 core) |
| **ChesslabNNet10** | **CLPext 0.5 bitboards** | **K7NN 896** | **3441 (1 core), 3491 (4 cores)** |

The move from NNet9 to NNet10 gained about 100 Elo: roughly 40 from the bigger, better-trained net, the rest from CLPext's search.

---

## Credits

**K7 ChessLab**: engine design, testing and net training.
Search from CLPext 0.5; net code and opening book handling from ChesslabNNet9.
