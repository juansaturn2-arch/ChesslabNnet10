#!/usr/bin/env python3
"""
k7_spsa.py -- SPSA tuner for ChesslabNNet10 search parameters (33 S_ options).

How it works (same idea as Stockfish's fishtest tuning):
  every iteration, all parameters are nudged at once by +c or -c (random
  sign each). Engine "plus" (theta + delta) plays a game pair against engine
  "minus" (theta - delta), both colours, same opening. If "plus" scores
  better, every parameter moves a little in the direction of its +delta.
  Over thousands of game pairs the values drift to stronger settings.

Needs: Python 3 + python-chess   (pip install chess)
Run:   python k7_spsa.py --engine ChesslabNNet10_bmi2.exe --net k7net.bin --workers 6 --tc 10+0.1
       (optional --start weights.ini to start from a weights file)

  --workers   games played at the same time (use cores - 2; each engine 1 thread)
  --tc        time control per game, "base+inc" in seconds (default 5+0.05)
  --pairs     total game pairs to play (default 10000 = 20000 games)
  --resume    continue from k7_spsa_state.json (default: on if the file exists)

Progress is saved after every game pair to the state file, so you can stop
it (Ctrl+C or the GUI's Stop) and start it again later.
SAFE SAVING: the state is written to a temp file first and then swapped in,
so stopping or killing the tuner can never leave a broken state file.
Every 50 pairs it also writes  <state>.bak  and  weights_tuned.ini  (the
current values as setoption lines) NEXT TO THE ENGINE EXE, so a run is never
lost -- even if the tuner is killed.
If the state file cannot be read (or belongs to another engine), the tuner
STOPS and tells you -- it never starts over by itself.
Rename weights_tuned.ini to weights.ini next to the exe and NNet10 loads it.
"""
import argparse, json, os, random, sys, threading, time
import concurrent.futures as cf
import chess, chess.engine

# NNet10 UCI option: (start, min, max, c_end)   c_end = step size near the end
# Start / min / max = the engine's own defaults (CLPext 0.5 tuned values).
PARAMS = {
    "S_RfpDepth":        (8,     4,    14,   1),
    "S_RfpMargin":       (75,   30,   150,   5),
    "S_RfpImproving":    (60,    0,   120,   4),
    "S_RazorDepth":      (3,     1,     6,   1),
    "S_RazorMargin":     (220, 100,   400,  12),
    "S_NmpBase":         (4,     2,     6,   1),
    "S_NmpDepthDiv":     (4,     2,     8,   1),
    "S_NmpEvalDiv":      (200,  80,   400,  12),
    "S_NmpVerifyDepth":  (12,    8,    20,   1),
    "S_ProbcutDepth":    (5,     3,    10,   1),
    "S_ProbcutMargin":   (200,  80,   400,  12),
    "S_IirDepth":        (4,     2,     8,   1),
    "S_LmpBase":         (3,     1,     8,   1),
    "S_FutDepth":        (8,     4,    12,   1),
    "S_FutBase":         (90,   30,   200,   6),
    "S_FutMul":          (85,   30,   200,   6),
    "S_HistPruneDepth":  (6,     2,    10,   1),
    "S_HistPrune":       (3000, 500, 8000, 250),
    "S_SeeQuiet":        (55,   20,   120,   4),
    "S_SeeCapture":      (95,   40,   200,   6),
    "S_LmrBase":         (80,   20,   150,   5),
    "S_LmrDiv":          (230, 150,   400,  10),
    "S_LmrHistDiv":      (8000, 2000, 20000, 500),
    "S_SeDepth":         (7,     4,    12,   1),
    "S_SeMargin":        (2,     1,     5,   1),
    "S_SeDouble":        (20,    0,    60,   3),
    "S_AspDelta":        (20,    8,    60,   2),
    "S_QsDelta":         (180,  50,   400,  12),
    "S_HistBonusMul":    (170,  50,   400,  12),
    "S_HistBonusMax":    (1700, 500, 4000, 120),
    "S_CorrWeight":      (256,   0,   512,  16),
    "S_TmDrop":          (130, 100,   200,   8),
    "S_TmDropBig":       (160, 100,   250,  10),
}

def atomic_write(path, text):
    """write to path.tmp, flush to disk, then swap it in: never a half-written file"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def weights_text(theta, k=None):
    head = "# ChesslabNNet10 search values from k7_spsa.py"
    head += f" (pair {k})\n" if k is not None else "\n"
    head += "# Rename to weights.ini next to the engine exe: NNet10 loads it at start-up.\n"
    return head + "".join(f"setoption name {n} value {int(round(theta[n]))}\n" for n in PARAMS)

def read_state(path):
    """the state dict, or None if missing; raises ValueError if unreadable"""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    if not isinstance(st, dict) or "theta" not in st or "k" not in st:
        raise ValueError("not a tuner state file")
    return st

def pname(name):
    """'RfpMargin' or 'S_RfpMargin' (any case) -> the PARAMS key, or None"""
    n = name.strip()
    for k in PARAMS:
        if n.lower() == k.lower() or ("S_" + n).lower() == k.lower():
            return k
    return None

R_END = 0.002          # fishtest default: a_end = R_END * c_end^2
ALPHA, GAMMA = 0.602, 0.101

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6", "e2e4 c7c5 g1f3 d7d6", "d2d4 d7d5 c2c4 e7e6", "d2d4 g8f6 c2c4 g7g6",
    "e2e4 e7e6 d2d4 d7d5", "e2e4 c7c6 d2d4 d7d5", "c2c4 e7e5 b1c3 g8f6", "g1f3 d7d5 g2g3 g8f6",
    "d2d4 g8f6 c2c4 e7e6", "e2e4 c7c5 b1c3 b8c6", "e2e4 e7e5 f1c4 g8f6", "d2d4 d7d5 g1f3 g8f6",
    "e2e4 d7d6 d2d4 g8f6", "c2c4 c7c5 g1f3 g8f6", "e2e4 g7g6 d2d4 f8g7", "d2d4 f7f5 g2g3 g8f6",
    "e2e4 c7c5 c2c3 g8f6", "b2b3 e7e5 c1b2 b8c6", "e2e4 e7e5 d2d4 e5d4", "d2d4 g8f6 g1f3 b7b6",
    "d2d4 d7d5 c2c4 c7c6", "e2e4 e7e5 g1f3 g8f6", "e2e4 c7c5 g1f3 e7e6", "d2d4 g8f6 c2c4 c7c5",
    "c2c4 g8f6 b1c3 e7e6", "e2e4 d7d5 e4d5 d8d5", "g1f3 g8f6 c2c4 b7b6", "d2d4 e7e6 c2c4 f8b4",
    "e2e4 b8c6 d2d4 d7d5", "f2f4 d7d5 g1f3 g8f6", "d2d4 d7d5 c2c4 d5c4", "e2e4 e7e5 b1c3 g8f6",
    "e2e4 c7c5 g1f3 b8c6", "d2d4 g8f6 c2c4 d7d6", "c2c4 e7e6 b1c3 d7d5", "e2e4 g8f6 e4e5 f6d5",
]

def _line_to_uci(line, plies):
    """FEN/EPD stays as it is; a move list (UCI or SAN, move numbers allowed)
    becomes a UCI move string cut to `plies` half-moves (0 = whole line)."""
    if "/" in line:
        return " ".join(line.split()[:6])
    b = chess.Board()
    out = []
    for tok in line.replace("...", " ").split():
        if tok in ("1-0", "0-1", "1/2-1/2", "*") or tok.startswith(("{", ";")):
            break
        tok = tok.split(".")[-1]          # "1.e4" -> "e4", "12." -> ""
        if not tok:
            continue
        try:
            m = chess.Move.from_uci(tok)
            if m not in b.legal_moves:
                raise ValueError
        except ValueError:
            try:
                m = b.parse_san(tok)
            except ValueError:
                return None                # not a move line
        b.push(m); out.append(m.uci())
        if plies and len(out) >= plies:
            break
    return " ".join(out) if out else None


def load_openings(path, plies=8):
    if not path:
        return OPENINGS
    ops, seen = [], set()
    text = open(path, encoding="utf-8", errors="ignore").read()
    if "[Event" in text or "[White" in text:              # a PGN file
        import io, chess.pgn
        fh = io.StringIO(text)
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            mv = [m.uci() for m in g.mainline_moves()]
            if plies: mv = mv[:plies]
            if mv:
                op = " ".join(mv)
                if op not in seen: seen.add(op); ops.append(op)
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", ";", "[")):
                continue
            op = _line_to_uci(line, plies)
            if op and op not in seen:
                seen.add(op); ops.append(op)
    print(f"openings: {len(ops)} unique ({plies} plies) from {os.path.basename(path)}", flush=True)
    return ops or OPENINGS

def start_board(op):
    if "/" in op:                     # FEN / EPD
        parts = op.split()
        return chess.Board(" ".join(parts[:4]) + (" 0 1" if len(parts) < 6 else ""))
    b = chess.Board()
    for m in op.split():
        b.push_uci(m)
    return b

def play_game(eng_white, eng_black, board, base, inc):
    clock = {chess.WHITE: base, chess.BLACK: base}
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        eng = eng_white if board.turn == chess.WHITE else eng_black
        t0 = time.time()
        try:
            r = eng.play(board, chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                                    white_inc=inc, black_inc=inc))
        except chess.engine.EngineError:
            return 0.0 if board.turn == chess.WHITE else 1.0
        clock[board.turn] -= time.time() - t0 - inc
        if clock[board.turn] < 0:                       # flag
            return 0.0 if board.turn == chess.WHITE else 1.0
        board.push(r.move)
    o = board.outcome(claim_draw=True)
    if o is None or o.winner is None:
        return 0.5
    return 1.0 if o.winner == chess.WHITE else 0.0

class Worker:
    """two engine processes reused for many games"""
    def __init__(self, engine, net, hashmb):
        self.p = chess.engine.SimpleEngine.popen_uci(engine)
        self.m = chess.engine.SimpleEngine.popen_uci(engine)
        for e in (self.p, self.m):
            cfg = {"NetFile": net, "Threads": 1, "Hash": hashmb}
            if "OwnBook" in e.options:
                cfg["OwnBook"] = False          # tune the search, not the book
            missing = [n for n in PARAMS if n not in e.options]
            if missing:
                name = e.id.get("name", "?")
                self.close()
                sys.exit(f"ERROR: engine '{name}' does not have these UCI options: {', '.join(missing)}\n"
                         "This k7_spsa.py is for ChesslabNNet10 (options named S_...).")
            e.configure(cfg)

    def pair(self, plus, minus, opening, base, inc):
        self.p.configure(plus)
        self.m.configure(minus)
        score = 0.0
        for flip in (0, 1):
            board = start_board(opening)
            if flip == 0:
                score += play_game(self.p, self.m, board, base, inc)
            else:
                score += 1.0 - play_game(self.m, self.p, board, base, inc)
        return score - 1.0            # result of "plus": -1 .. +1

    def close(self):
        for e in (self.p, self.m):
            try: e.quit()
            except Exception: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--pairs", type=int, default=10000)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--openings", default="")
    ap.add_argument("--state", default="k7_spsa_state.json")
    ap.add_argument("--start", default="", help="weights.ini / setoption file to start from")
    ap.add_argument("--book-plies", type=int, default=8, help="half-moves taken from each opening line (0 = all)")
    args, extra = ap.parse_known_args()
    if extra:
        print("note: ignoring unknown options: " + " ".join(extra), flush=True)

    base, inc = (float(x) for x in args.tc.split("+"))
    openings = load_openings(args.openings, args.book_plies)
    names = list(PARAMS)
    N = args.pairs
    A = 0.1 * N

    st = None
    try:
        st = read_state(args.state)
    except Exception as e:
        bak = args.state + ".bak"
        try:
            st = read_state(bak)
        except Exception:
            st = None
        if st:
            print(f"WARNING: {os.path.basename(args.state)} is damaged ({e}) -- resuming from the backup "
                  f"{os.path.basename(bak)} (pair {st['k']})", flush=True)
        else:
            sys.exit(f"ERROR: the state file {args.state} cannot be read ({e}).\n"
                     "Nothing was started, so nothing was overwritten. Send the file for recovery, or\n"
                     "rename/delete it yourself to start a new run.")
    if st and set(st["theta"]) != set(PARAMS):
        sys.exit(f"ERROR: {args.state} belongs to another engine (its parameter names differ from NNet10's).\n"
                 "Nothing was started. Rename or move that file yourself, then start again.")
    if st:
        theta, k = st["theta"], st["k"]
        print(f"resuming at pair {k}")
    else:
        theta, k = {n: float(PARAMS[n][0]) for n in names}, 0
        if args.start:
            got = 0
            for line in open(args.start, encoding="utf-8", errors="ignore"):
                t = line.replace("=", " ").split()
                if len(t) >= 5 and t[0] == "setoption": name, val = t[2], t[4]
                elif len(t) >= 2: name, val = t[0], t[1]
                else: continue
                name = pname(name)
                if name:
                    try: theta[name] = max(PARAMS[name][1], min(PARAMS[name][2], float(val))); got += 1
                    except ValueError: pass
            print(f"start values: {got} read from {args.start}")

    c_end = {n: PARAMS[n][3] for n in names}
    a_end = {n: R_END * c_end[n] ** 2 for n in names}
    c0 = {n: c_end[n] * N ** GAMMA for n in names}
    a0 = {n: a_end[n] * (A + N) ** ALPHA for n in names}

    wfile = os.path.join(os.path.dirname(os.path.abspath(args.engine)), "weights_tuned.ini")
    atomic_write(wfile, weights_text(theta, k))
    print(f"current values are kept up to date in {wfile}", flush=True)

    lock = threading.Lock()
    workers = [Worker(args.engine, args.net, args.hash) for _ in range(args.workers)]
    free = list(workers)

    def clamp(n, v):
        return max(PARAMS[n][1], min(PARAMS[n][2], v))

    def one_pair(kk):
        with lock:
            w = free.pop()
            delta = {n: random.choice((-1, 1)) for n in names}
            ck = {n: c0[n] / (kk + 1) ** GAMMA for n in names}
            plus  = {n: int(round(clamp(n, theta[n] + ck[n] * delta[n]))) for n in names}
            minus = {n: int(round(clamp(n, theta[n] - ck[n] * delta[n]))) for n in names}
            op = random.choice(openings)
        try:
            r = w.pair(plus, minus, op, base, inc)
        finally:
            with lock:
                free.append(w)
        return kk, r, delta, ck

    t0 = time.time(); done = 0; wins = 0.0
    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = set()
            nxt = k
            while nxt < N and len(futs) < args.workers:
                futs.add(ex.submit(one_pair, nxt)); nxt += 1
            while futs:
                fin, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
                for f in fin:
                    kk, r, delta, ck = f.result()
                    with lock:
                        for n in names:
                            ak = a0[n] / (A + kk + 1) ** ALPHA
                            theta[n] = clamp(n, theta[n] + ak * r / (ck[n] * delta[n]))
                        k = max(k, kk + 1); done += 1
                        state_txt = json.dumps({"theta": theta, "k": k}, indent=1)
                        atomic_write(args.state, state_txt)
                        if done % 50 == 0:
                            atomic_write(args.state + ".bak", state_txt)
                            atomic_write(wfile, weights_text(theta, k))
                    if done % 20 == 0:
                        rate = done / (time.time() - t0) * 3600
                        print(f"pair {k}/{N}  ({rate:.0f} pairs/hour)  " +
                              " ".join(f"{n}={theta[n]:.1f}" for n in names), flush=True)
                    if nxt < N:
                        futs.add(ex.submit(one_pair, nxt)); nxt += 1
    except KeyboardInterrupt:
        print("\nstopped -- progress saved, run again to resume")
    finally:
        for w in workers:
            w.close()

    print("\nCurrent tuned values (Arena: engine options, or send these to the engine):")
    for n in names:
        print(f"setoption name {n} value {int(round(theta[n]))}")
    atomic_write(wfile, weights_text(theta, k))
    print(f"\nsaved to {wfile} -- rename it to weights.ini next to the exe to use it")

if __name__ == "__main__":
    main()
