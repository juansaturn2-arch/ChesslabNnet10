#!/usr/bin/env python3
"""
k7_spsa_gui.py -- K7 ChessLab SPSA Tuner GUI
A tkinter front-end for k7_spsa.py. Put this file in the SAME folder as
k7_spsa.py and run it (double-click, IDLE F5, or: python k7_spsa_gui.py).

Needs: Python 3 + python-chess   (pip install chess)
"""
import json, os, queue, re, subprocess, sys, threading, time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "k7_spsa.py")
SETTINGS = os.path.join(HERE, "k7_spsa_gui.json")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

try:
    sys.path.insert(0, HERE)
    import k7_spsa                     # only to read PARAMS (main() does not run)
    PARAMS = k7_spsa.PARAMS
except Exception as e:                 # missing file or python-chess
    PARAMS = {}
    IMPORT_ERR = str(e)
else:
    IMPORT_ERR = ""

PAIR_RE = re.compile(r"pair (\d+)/(\d+)\s+\((\d+) pairs/hour\)")


def python_exe():
    """python.exe (not pythonw.exe) so the tuner's output can be read"""
    exe = sys.executable
    d, f = os.path.split(exe)
    if f.lower() == "pythonw.exe" and os.path.exists(os.path.join(d, "python.exe")):
        return os.path.join(d, "python.exe")
    return exe


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("K7 ChessLab SPSA Tuner")
        self.geometry("980x720")
        self.minsize(820, 600)
        ttk.Style(self).theme_use("clam")

        self.proc = None
        self.q = queue.Queue()
        self.total_pairs = 0

        self.v = {k: tk.StringVar() for k in
                  ("engine", "net", "workers", "tc", "pairs", "hash", "openings", "state", "plies")}
        self.status = tk.StringVar(value="Idle")
        self.rate = tk.StringVar(value="")

        self._build()
        self._load_settings()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_output)
        self.after(1000, self._refresh_table)

        if IMPORT_ERR:
            self._log(f"Could not load k7_spsa.py: {IMPORT_ERR}\n"
                      "Put this GUI next to k7_spsa.py and run: pip install chess\n")

    # ---------------------------------------------------------------- layout
    def _build(self):
        top = ttk.LabelFrame(self, text=" Setup ")
        top.pack(fill="x", padx=10, pady=(10, 5))
        top.columnconfigure(1, weight=1)

        def file_row(r, label, key, types, save=False):
            ttk.Label(top, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(top, textvariable=self.v[key]).grid(row=r, column=1, sticky="ew", padx=4)
            cmd = (lambda: self._browse_save(key, types)) if save else (lambda: self._browse(key, types))
            ttk.Button(top, text="Browse...", command=cmd).grid(row=r, column=2, padx=6)

        file_row(0, "Engine (.exe)", "engine", [("Engine", "*.exe"), ("All files", "*.*")])
        file_row(1, "Net file", "net", [("Nets", "*.bin *.nnue"), ("All files", "*.*")])
        file_row(2, "Openings (optional)", "openings", [("Book / EPD / text", "*.txt *.epd *.pgn"), ("All files", "*.*")])
        file_row(3, "State file", "state", [("JSON", "*.json")], save=True)

        nums = ttk.Frame(top)
        nums.grid(row=4, column=0, columnspan=3, sticky="w", padx=6, pady=(6, 4))
        for i, (lab, key, w) in enumerate((("Workers", "workers", 5), ("Time control", "tc", 9),
                                           ("Total pairs", "pairs", 8), ("Hash MB", "hash", 5),
                                           ("Book plies", "plies", 4))):
            ttk.Label(nums, text=lab).grid(row=0, column=i * 2, padx=(0 if i == 0 else 14, 4))
            ttk.Entry(nums, textvariable=self.v[key], width=w).grid(row=0, column=i * 2 + 1)
        ttk.Label(top, text="Workers = games at once (cores - 2).  Time control = base+inc seconds.  "
                            "Book plies = moves taken from each book line.  Keep Total pairs the same when resuming.",
                  foreground="#666").grid(row=5, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 6))

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=10, pady=4)
        self.b_start = ttk.Button(btns, text="Start / Resume", command=self._start)
        self.b_stop = ttk.Button(btns, text="Stop", command=self._stop, state="disabled")
        self.b_check = ttk.Button(btns, text="Check engine", command=self._check_engine)
        self.b_reset = ttk.Button(btns, text="Reset progress", command=self._reset)
        for b in (self.b_start, self.b_stop, self.b_check, self.b_reset):
            b.pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Copy setoption lines", command=self._copy).pack(side="right")
        ttk.Button(btns, text="Save weights.ini", command=self._save_weights).pack(side="right", padx=(0, 6))

        prog = ttk.Frame(self)
        prog.pack(fill="x", padx=10, pady=(4, 2))
        self.bar = ttk.Progressbar(prog, maximum=1)
        self.bar.pack(fill="x")
        st = ttk.Frame(self)
        st.pack(fill="x", padx=10)
        ttk.Label(st, textvariable=self.status, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(st, textvariable=self.rate).pack(side="right")

        pane = ttk.PanedWindow(self, orient="vertical")
        pane.pack(fill="both", expand=True, padx=10, pady=(6, 10))

        tf = ttk.LabelFrame(pane, text=" Parameters ")
        cols = ("param", "start", "current", "change", "range")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=10)
        for c, w, txt in zip(cols, (160, 80, 90, 80, 120),
                             ("Parameter", "Start", "Current", "Change", "Min - Max")):
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor="w" if c == "param" else "center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("up", foreground="#0a7a2a")
        self.tree.tag_configure("down", foreground="#b3261e")
        for n, (s, lo, hi, _) in PARAMS.items():
            self.tree.insert("", "end", iid=n, values=(n, s, s, "0", f"{lo} - {hi}"))
        pane.add(tf, weight=3)

        lf = ttk.LabelFrame(pane, text=" Log ")
        self.log = tk.Text(lf, height=8, wrap="none", font=("Consolas", 9),
                           bg="#111", fg="#ddd", insertbackground="#ddd")
        lsb = ttk.Scrollbar(lf, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        self.log.pack(side="left", fill="both", expand=True)
        lsb.pack(side="right", fill="y")
        pane.add(lf, weight=2)

    # ---------------------------------------------------------------- settings
    def _load_settings(self):
        d = {"engine": "", "net": "", "workers": "6", "tc": "5+0.05", "pairs": "10000",
             "hash": "16", "openings": "", "plies": "8", "state": os.path.join(HERE, "k7_spsa_state.json")}
        try:
            with open(SETTINGS, encoding="utf-8") as f:
                d.update(json.load(f))
        except Exception:
            pass
        for k, var in self.v.items():
            var.set(str(d.get(k, "")))

    def _save_settings(self):
        try:
            with open(SETTINGS, "w", encoding="utf-8") as f:
                json.dump({k: v.get() for k, v in self.v.items()}, f, indent=1)
        except Exception:
            pass

    def _browse(self, key, types):
        p = filedialog.askopenfilename(filetypes=types, initialdir=self._initdir(key))
        if p:
            self.v[key].set(os.path.normpath(p))

    def _browse_save(self, key, types):
        p = filedialog.asksaveasfilename(filetypes=types, defaultextension=".json",
                                         initialdir=self._initdir(key), confirmoverwrite=False)
        if p:
            self.v[key].set(os.path.normpath(p))

    def _initdir(self, key):
        cur = self.v[key].get()
        return os.path.dirname(cur) if cur and os.path.dirname(cur) else HERE

    # ---------------------------------------------------------------- helpers
    def _log(self, text):
        self.log.insert("end", text)
        if int(self.log.index("end-1c").split(".")[0]) > 3000:
            self.log.delete("1.0", "500.0")
        self.log.see("end")

    def _read_state(self):
        """state dict (falls back to the .bak copy), or None if there is none"""
        for p in (self.v["state"].get(), self.v["state"].get() + ".bak"):
            try:
                with open(p, encoding="utf-8") as f:
                    st = json.load(f)
                if isinstance(st, dict) and "theta" in st:
                    return st
            except Exception:
                pass
        return None

    def _state_damaged(self):
        p = self.v["state"].get()
        return os.path.exists(p) and self._read_state() is None

    def _validate(self):
        e, n = self.v["engine"].get().strip(), self.v["net"].get().strip()
        if not os.path.isfile(SCRIPT):
            return "k7_spsa.py was not found next to this GUI."
        if not os.path.isfile(e):
            return "Pick the engine .exe."
        if not os.path.isfile(n):
            return "Pick the net file."
        o = self.v["openings"].get().strip()
        if o and not os.path.isfile(o):
            return "Openings file not found (leave it empty to use the built-in openings)."
        try:
            if int(self.v["workers"].get()) < 1 or int(self.v["pairs"].get()) < 1 \
                    or int(self.v["hash"].get()) < 1 or int(self.v["plies"].get()) < 1:
                raise ValueError
            b, i = self.v["tc"].get().split("+")
            float(b), float(i)
        except Exception:
            return "Workers, pairs, hash and book plies must be whole numbers; time control like 5+0.05."
        return ""

    def _set_running(self, running):
        self.b_start.configure(state="disabled" if running else "normal")
        self.b_stop.configure(state="normal" if running else "disabled")
        self.b_reset.configure(state="disabled" if running else "normal")
        self.b_check.configure(state="disabled" if running else "normal")

    # ---------------------------------------------------------------- actions
    def _start(self):
        err = self._validate()
        if err:
            messagebox.showwarning("SPSA Tuner", err)
            return
        self._save_settings()
        self.total_pairs = int(self.v["pairs"].get())
        if self._state_damaged():
            messagebox.showerror("SPSA Tuner", "The state file cannot be read.\n"
                                 "Not starting, so nothing gets overwritten. Send the file for recovery,\n"
                                 "or rename it yourself to start a new run.")
            return
        st = self._read_state()
        if st and st.get("k", 0) >= self.total_pairs:
            messagebox.showinfo("SPSA Tuner", "This run is already finished.\n"
                                "Raise Total pairs, or Reset progress to start a new run.")
            return
        cmd = [python_exe(), "-u", SCRIPT,
               "--engine", self.v["engine"].get().strip(),
               "--net", self.v["net"].get().strip(),
               "--workers", self.v["workers"].get().strip(),
               "--tc", self.v["tc"].get().strip(),
               "--pairs", self.v["pairs"].get().strip(),
               "--hash", self.v["hash"].get().strip(),
               "--state", self.v["state"].get().strip()]
        if self.v["openings"].get().strip():
            cmd += ["--openings", self.v["openings"].get().strip(),
                    "--book-plies", self.v["plies"].get().strip()]
        try:
            self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(self.v["engine"].get()) or HERE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, encoding="utf-8", errors="replace",
                                         creationflags=NO_WINDOW)
        except Exception as e:
            messagebox.showerror("SPSA Tuner", f"Could not start the tuner:\n{e}")
            return
        self.start_time = time.time()
        self._log(f"\n=== started {time.strftime('%H:%M:%S')} "
                  f"({'resuming at pair ' + str(st['k']) if st else 'new run'}) ===\n")
        self.status.set("Running...")
        self._set_running(True)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(line)
        proc.wait()
        self.q.put(None)

    def _stop(self):
        if not self.proc:
            return
        # (the tuner saves its state atomically, so a hard stop cannot damage it)
        self.status.set("Stopping...")
        self._kill_tree()
        self._log("\n=== stopped -- progress is saved, press Start / Resume to continue ===\n")

    def _kill_tree(self):
        """kill the tuner AND its engine processes"""
        if not self.proc or self.proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=NO_WINDOW)
        else:
            self.proc.terminate()

    def _reset(self):
        p = self.v["state"].get()
        if not os.path.exists(p):
            messagebox.showinfo("SPSA Tuner", "There is no saved progress yet.")
            return
        if messagebox.askyesno("Reset progress",
                               "Delete the saved progress and start the next run from the NNet10 default values?"):
            try:
                os.remove(p)
                self._log("=== progress reset ===\n")
                self._refresh_table(once=True)
            except Exception as e:
                messagebox.showerror("SPSA Tuner", str(e))

    def _copy(self):
        st = self._read_state()
        if not st:
            if self._state_damaged():
                messagebox.showerror("SPSA Tuner", "The state file cannot be read, so there are no tuned values to copy.\n"
                                     "Do NOT start a new run -- look for weights_tuned.ini next to the engine,\n"
                                     "or send the state file for recovery.")
            else:
                messagebox.showinfo("SPSA Tuner", "No tuning progress yet -- these would just be the default values.")
            return
        theta = st["theta"]
        lines = "\n".join(f"setoption name {n} value {int(round(theta[n]))}" for n in PARAMS)
        self.clipboard_clear()
        self.clipboard_append(lines)
        self._log("Copied setoption lines to the clipboard:\n" + lines + "\n")

    def _save_weights(self):
        """write the tuned values as weights.ini next to the engine (NNet10 reads it at start-up)"""
        st = self._read_state()
        if not st:
            messagebox.showinfo("SPSA Tuner", "No tuned values yet (or the state file cannot be read).")
            return
        e = self.v["engine"].get().strip()
        folder = os.path.dirname(e) if e else HERE
        path = os.path.join(folder, "weights.ini")
        if os.path.exists(path) and not messagebox.askyesno(
                "Save weights.ini", f"{path} already exists.\nReplace it with the tuned values (pair {st.get('k', 0)})?"):
            return
        try:
            text = (f"# ChesslabNNet10 search values from k7_spsa.py (pair {st.get('k', 0)})\n" +
                    "".join(f"setoption name {n} value {int(round(st['theta'][n]))}\n" for n in PARAMS))
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)
            self._log(f"Saved {path} -- NNet10 loads it the next time it starts.\n")
        except Exception as ex:
            messagebox.showerror("SPSA Tuner", str(ex))

    def _check_engine(self):
        e = self.v["engine"].get().strip()
        if not os.path.isfile(e):
            messagebox.showwarning("SPSA Tuner", "Pick the engine .exe first.")
            return
        self.b_check.configure(state="disabled")
        self._log(f"Checking {os.path.basename(e)}...\n")

        def work():
            try:
                import chess.engine
                eng = chess.engine.SimpleEngine.popen_uci(
                    e, cwd=os.path.dirname(e) or None,
                    creationflags=NO_WINDOW) if os.name == "nt" else chess.engine.SimpleEngine.popen_uci(e)
                opts = eng.options
                name = eng.id.get("name", "?")
                eng.quit()
                need = list(PARAMS) + ["NetFile", "Threads", "Hash"]
                missing = [n for n in need if n not in opts]
                msg = f"Engine: {name}\n"
                if missing:
                    msg += ("MISSING UCI options: " + ", ".join(missing) +
                            "\nThe tuner will stop with an error on this engine -- "
                            "it needs ChesslabNNet10 (options named S_...).\n")
                else:
                    msg += f"OK -- all {len(PARAMS)} tunable options plus NetFile/Threads/Hash found.\n"
                    cur = [f"{n}={opts[n].default}" for n in PARAMS
                           if opts[n].default is not None and str(opts[n].default) != str(PARAMS[n][0])]
                    if cur:
                        msg += "Note: engine defaults differ from the tuner's start values: " + ", ".join(cur) + "\n"
            except Exception as ex:
                msg = f"Check failed: {ex}\n"
            self.q.put(("check", msg))

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- polling
    def _poll_output(self):
        try:
            while True:
                item = self.q.get_nowait()
                if item is None:
                    code = self.proc.returncode if self.proc else 0
                    self.proc = None
                    self._set_running(False)
                    st = self._read_state()
                    if st and st.get("k", 0) >= self.total_pairs:
                        self.status.set("Finished -- copy the setoption lines")
                    elif code not in (0, None) and self.status.get() != "Stopping...":
                        self.status.set(f"Tuner stopped with an error (code {code}) -- see log")
                    else:
                        self.status.set("Stopped (progress saved)")
                    self.rate.set("")
                    self._refresh_table(once=True)
                elif isinstance(item, tuple) and item[0] == "check":
                    self._log(item[1])
                    self.b_check.configure(state="normal" if not self.proc else "disabled")
                else:
                    m = PAIR_RE.search(item)
                    if m:
                        k, n, r = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        left = (n - k) / r if r else 0
                        self.rate.set(f"{r} pairs/hour   ETA {int(left)}h {int(left % 1 * 60)}m")
                        # every ~200 pairs keep the full value line in the log too
                        self._log(item if k % 200 < 20 else f"pair {k}/{n}\n")
                    else:
                        self._log(item)
        except queue.Empty:
            pass
        self.after(100, self._poll_output)

    def _refresh_table(self, once=False):
        st = self._read_state()
        total = int(self.v["pairs"].get() or 0) if self.v["pairs"].get().isdigit() else 0
        if st:
            k = st.get("k", 0)
            if total:
                self.bar.configure(maximum=total, value=min(k, total))
            if not self.proc and self.status.get() == "Idle":
                self.status.set(f"Saved progress: pair {k} of {total} -- Start will resume")
            for n, (s, lo, hi, _) in PARAMS.items():
                cur = st["theta"].get(n, s)
                d = cur - s
                tag = "up" if d > 0.5 else "down" if d < -0.5 else ""
                if self.tree.exists(n):
                    self.tree.item(n, values=(n, s, f"{cur:.1f}", f"{d:+.1f}", f"{lo} - {hi}"),
                                   tags=(tag,))
        else:
            self.bar.configure(value=0)
            for n, (s, lo, hi, _) in PARAMS.items():
                if self.tree.exists(n):
                    self.tree.item(n, values=(n, s, s, "0", f"{lo} - {hi}"), tags=())
            if not self.proc and self.status.get().startswith("Saved progress"):
                self.status.set("Idle")
        if not once:
            self.after(2000, self._refresh_table)

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("SPSA Tuner", "The tuner is running. Stop it and exit?\n"
                                                     "(Progress is saved.)"):
                return
            self._kill_tree()
        self._save_settings()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
