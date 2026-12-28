"""Zmieniacz głosu na żywo.
Instalacja:  pip install numpy sounddevice soundfile pynput
Start:       python zmieniacz_glosu.py
"""
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

SR, N, H = 48000, 2048, 512
K = np.arange(N // 2 + 1)
WIN = np.hanning(N + 1)[:-1]
ADVANCE = 2 * np.pi * H * K / N


def envelope(mag):
    """Obwiednia widma (barwa głosu) wyznaczona cepstrum."""
    c = np.fft.irfft(np.log(mag + 1e-9))
    c[60:-59] = 0
    return np.exp(np.fft.rfft(c).real)


def analyze(x):
    """Mediana wysokości tonu i średnia obwiednia z dźwięcznych fragmentów."""
    pitches, envs = [], []
    for i in range(0, len(x) - N, H):
        f = x[i:i + N]
        if np.sqrt(np.mean(f ** 2)) < 0.01:
            continue
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, 2 * N)) ** 2)[:N]
        lo, hi = SR // 400, SR // 60
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] < 0.4 * ac[0]:
            continue
        pitches.append(SR / lag)
        envs.append(np.log(envelope(np.abs(np.fft.rfft(f * WIN)))))
    if len(pitches) < 20:
        raise ValueError("Za mało wyraźnej mowy. Nagraj kilka sekund bez muzyki i szumu.")
    return float(np.median(pitches)), np.mean(envs, axis=0)


def load_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    t = np.arange(int(len(x) * SR / sr)) * sr / SR
    return np.interp(t, np.arange(len(x)), x)


class Engine:
    def __init__(self):
        self.p = dict(pitch=0.0, formant=1.0, match=0.0, echo=0.0, gate=0.005,
                      volume=1.0, deep=0.0, growl=0.0, drive=0.0, mode="normal", bypass=False)
        self.eq_log = np.zeros(len(K))
        self.match_ratio = None
        self.level = 0.0
        self.reset()

    def reset(self):
        self.inbuf, self.outbuf = np.zeros(N), np.zeros(N)
        self.last_ph, self.sum_ph = np.zeros(len(K)), np.zeros(len(K))
        self.echo, self.pos = np.zeros(int(SR * 0.25)), 0
        self.deep_ph, self.t = np.zeros(len(K)), 0

    def process(self, block):
        p = self.p
        self.level = float(np.sqrt(np.mean(block ** 2)))
        if self.level < p["gate"]:
            block = np.zeros_like(block)
        self.inbuf = np.concatenate([self.inbuf[H:], block])
        X = np.fft.rfft(self.inbuf * WIN)
        mag, ph = np.abs(X), np.angle(X)
        dev = (ph - self.last_ph - ADVANCE + np.pi) % (2 * np.pi) - np.pi
        self.last_ph = ph
        true_bin = K + dev * N / (2 * np.pi * H)

        ratio = 2 ** (p["pitch"] / 12)
        if self.match_ratio:
            ratio *= self.match_ratio ** p["match"]
        env = envelope(mag)
        src = K / ratio
        exc = np.interp(src, K, mag / env, right=0)
        freq = true_bin[np.clip(np.round(src).astype(int), 0, K[-1])] * ratio
        self.sum_ph = (self.sum_ph + 2 * np.pi * H / N * freq) % (2 * np.pi)

        new_env = np.interp(K / p["formant"], K, env)
        out_mag = exc * new_env * np.exp(self.eq_log * p["match"])
        phase = self.sum_ph
        if p["mode"] == "robot":
            phase = np.zeros(len(K))
        elif p["mode"] == "szept":
            phase = np.random.uniform(-np.pi, np.pi, len(K))
            out_mag = new_env * np.exp(self.eq_log * p["match"]) * np.mean(mag / env)

        spec = out_mag * np.exp(1j * phase)
        if p["deep"] > 0:  # drugi głos oktawę niżej
            low = src * 2
            f2 = true_bin[np.clip(np.round(low).astype(int), 0, K[-1])] * ratio / 2
            self.deep_ph = (self.deep_ph + 2 * np.pi * H / N * f2) % (2 * np.pi)
            exc2 = np.interp(low, K, mag / env, right=0)
            spec += p["deep"] * exc2 * new_env * np.exp(1j * self.deep_ph)
        self.outbuf += np.fft.irfft(spec) * WIN / 1.5
        y = self.outbuf[:H].copy()
        self.outbuf = np.concatenate([self.outbuf[H:], np.zeros(H)])

        t = (self.t + np.arange(H)) / SR
        self.t = (self.t + H) % SR
        y *= 1 - p["growl"] * (0.5 + 0.5 * np.sin(2 * np.pi * 45 * t))  # warkot
        if p["drive"] > 0:  # chrypa
            gain = 1 + 10 * p["drive"]
            y = np.tanh(y * gain) / np.sqrt(gain)
        idx = (self.pos + np.arange(H)) % len(self.echo)
        y += self.echo[idx] * p["echo"]
        self.echo[idx] = y
        self.pos = (self.pos + H) % len(self.echo)
        return np.clip(y * p["volume"], -1, 1)

    def callback(self, indata, outdata, frames, time, status):
        x = indata[:, 0].astype(float)
        y = x if self.p["bypass"] else self.process(x)
        outdata[:] = y[:, None]


# wysokość, formanty, echo, drugi głos, warkot, chrypa, tryb
PRESETS = {
    "Naturalny": (0, 1.0, 0, 0, 0, 0, "normal"),
    "Myszka": (8, 1.35, 0, 0, 0, 0, "normal"),
    "Wiewiórka": (11, 1.45, 0, 0, 0, 0, "normal"),
    "Demon": (-6, 0.8, 0.15, 0.7, 0.3, 0.25, "normal"),
    "Władca piekieł": (-9, 0.72, 0.4, 0.9, 0.45, 0.4, "normal"),
    "Upiór": (-3, 0.85, 0.5, 0.4, 0, 0, "szept"),
    "Olbrzym": (-8, 0.75, 0.2, 0, 0, 0, "normal"),
    "Robot": (0, 1.0, 0.25, 0, 0, 0, "robot"),
    "Szept": (0, 1.0, 0, 0, 0, 0, "szept"),
    "Streamer": (-2, 0.93, 0, 0.12, 0, 0.08, "normal"),
    "Elf": (5, 1.12, 0.2, 0, 0, 0, "normal"),
    "Krasnolud": (-4, 1.12, 0, 0.2, 0.1, 0.15, "normal"),
    "Kosmita": (6, 0.8, 0.3, 0.3, 0.6, 0, "normal"),
}


BG, CARD, TILE, TEXT, MUTED = "#1b1830", "#262241", "#353057", "#f2effa", "#a59fc4"
ACCENT, LIVE = "#ffb547", "#ff5d73"
FONT = "Segoe UI"


class App(tk.Tk):
    def __init__(self):
        try:  # ostry obraz w Windows
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        super().__init__()
        self.title("Zmieniacz głosu")
        self.configure(bg=BG, padx=18, pady=14)
        self.resizable(False, False)
        self.engine, self.stream = Engine(), None
        self.mine = self.target = None
        self.history = [0.0] * 48
        self.style()

        left, right = tk.Frame(self, bg=BG), tk.Frame(self, bg=BG)
        left.grid(row=0, column=0, sticky="n", padx=(0, 16))
        right.grid(row=0, column=1, sticky="n")

        self.label(left, "Zmieniacz głosu", size=22, bold=True, bg=BG).pack(anchor="w")
        self.current = self.label(left, "Naturalny", size=12, fg=ACCENT, bg=BG)
        self.current.pack(anchor="w")
        self.wave = tk.Canvas(left, width=432, height=80, bg=CARD, highlightthickness=0)
        self.wave.pack(pady=10)
        self.bars = [self.wave.create_line(8 + i * 8.9, 40, 8 + i * 8.9, 41, width=5,
                                           capstyle="round", fill=MUTED) for i in range(48)]

        grid = tk.Frame(left, bg=BG)
        grid.pack(fill="x")
        self.tiles = {}
        for i, name in enumerate(PRESETS):
            text = f"{name}\n{i + 1}" if i < 9 else f"{name}\n "
            tile = self.button(grid, text, lambda n=name: self.preset(n))
            tile.config(width=14, height=2)
            tile.grid(row=i // 3, column=i % 3, padx=3, pady=3, sticky="ew")
            grid.columnconfigure(i % 3, weight=1)
            self.tiles[name] = tile

        self.start_btn = self.button(left, "Włącz zmieniacz", self.toggle, ACCENT, BG)
        self.start_btn.config(font=(FONT, 14, "bold"), pady=9)
        self.start_btn.pack(fill="x", pady=(10, 4))
        self.bypass = tk.BooleanVar()
        ttk.Checkbutton(left, text="Odsłuch bez efektów (klawisz 0)", variable=self.bypass,
                        command=lambda: self.engine.p.update(bypass=self.bypass.get())).pack(anchor="w")

        devices = self.section(right, "Urządzenia")
        all_dev = list(enumerate(sd.query_devices()))
        self.inputs = [f"{i}: {d['name']}" for i, d in all_dev if d["max_input_channels"]]
        self.outputs = [f"{i}: {d['name']}" for i, d in all_dev if d["max_output_channels"]]
        self.in_box = self.combo(devices, "Mikrofon", self.inputs, sd.default.device[0], 0)
        self.out_box = self.combo(devices, "Wyjście", self.outputs, sd.default.device[1], 1)

        sliders = self.section(right, "Dopracuj brzmienie")
        self.vars = {}
        for row, (key, label, lo, hi) in enumerate([
                ("pitch", "Wysokość", -12, 12), ("formant", "Barwa", 0.7, 1.5),
                ("echo", "Echo", 0, 0.6), ("deep", "Głos demona", 0, 1),
                ("growl", "Warkot", 0, 0.8), ("drive", "Chrypa", 0, 1),
                ("gate", "Bramka szumów", 0, 0.05), ("volume", "Głośność", 0, 2)]):
            self.slider(sliders, key, label, lo, hi, row)

        samples = self.section(right, "Głos z próbek")
        self.my_btn = self.button(samples, "1. Nagraj mój głos (6 s)", self.record_mine)
        self.my_btn.grid(row=0, column=0, columnspan=3, sticky="ew", pady=2)
        self.button(samples, "2. Wczytaj próbki docelowe", self.load_samples).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=2)
        self.slider(samples, "match", "Siła dopasowania", 0, 1, 2)
        self.info = self.label(samples, "Brak próbek", fg=MUTED)
        self.info.grid(row=3, column=0, columnspan=3, sticky="w")

        for box in (self.in_box, self.out_box):
            box.bind("<<ComboboxSelected>>", self.restart)
        self.keys = queue.Queue()
        for i, name in enumerate(list(PRESETS)[:9]):
            self.bind(str(i + 1), lambda e, n=name: self.preset(n))
        self.bind("0", lambda e: self.toggle_bypass())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.mark("Naturalny")
        self.start_hotkeys()
        self.tick()

    def style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("Horizontal.TScale", background=ACCENT, troughcolor=TILE,
                    bordercolor=CARD, lightcolor=ACCENT, darkcolor=ACCENT)
        s.configure("TCombobox", fieldbackground=TILE, background=TILE, foreground=TEXT,
                    arrowcolor=TEXT, bordercolor=TILE, lightcolor=TILE, darkcolor=TILE)
        s.map("TCombobox", fieldbackground=[("readonly", TILE)], foreground=[("readonly", TEXT)])
        s.configure("TCheckbutton", background=BG, foreground=MUTED, font=(FONT, 10))
        s.map("TCheckbutton", background=[("active", BG)], foreground=[("active", TEXT)])
        self.option_add("*TCombobox*Listbox.background", TILE)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)

    def label(self, parent, text, size=10, fg=TEXT, bg=CARD, bold=False, **kw):
        return tk.Label(parent, text=text, fg=fg, bg=bg,
                        font=(FONT, size, "bold" if bold else "normal"), **kw)

    def button(self, parent, text, command, bg=TILE, fg=TEXT):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, relief="flat",
                         bd=0, activebackground=MUTED, activeforeground=BG,
                         cursor="hand2", font=(FONT, 10), pady=4)

    def section(self, parent, title):
        card = tk.Frame(parent, bg=CARD, padx=14, pady=8)
        card.pack(fill="x", pady=(0, 10))
        self.label(card, title, size=12, bold=True).pack(anchor="w", pady=(0, 4))
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="x")
        body.columnconfigure(1, weight=1)
        return body

    def combo(self, parent, label, values, default, row):
        self.label(parent, label, fg=MUTED).grid(row=row, column=0, sticky="w", padx=(0, 8))
        box = ttk.Combobox(parent, values=values, state="readonly", width=34)
        box.grid(row=row, column=1, pady=3, sticky="ew")
        for v in values:
            if v.startswith(f"{default}:"):
                box.set(v)
        return box

    def slider(self, parent, key, label, lo, hi, row):
        var = self.vars[key] = tk.DoubleVar(value=self.engine.p[key])
        shown = self.label(parent, "", fg=MUTED, width=5, anchor="e")

        def changed(*_):
            self.engine.p[key] = var.get()
            shown.config(text=f"{var.get():.2f}")

        var.trace_add("write", changed)
        self.label(parent, label, width=15, anchor="w").grid(row=row, column=0, sticky="w")
        ttk.Scale(parent, from_=lo, to=hi, variable=var, length=190).grid(row=row, column=1, sticky="ew")
        shown.grid(row=row, column=2)
        changed()

    def mark(self, name):
        for key, tile in self.tiles.items():
            tile.config(bg=ACCENT if key == name else TILE, fg=BG if key == name else TEXT)
        self.current.config(text=name or "Dopasowany z próbek")

    def preset(self, name):
        *values, mode = PRESETS[name]
        for key, value in zip(("pitch", "formant", "echo", "deep", "growl", "drive"), values):
            self.vars[key].set(value)
        self.vars["match"].set(0)
        self.bypass.set(False)
        self.engine.p.update(mode=mode, bypass=False)
        self.mark(name)

    def start_hotkeys(self):
        """Skróty Ctrl+Alt+cyfra działają także poza oknem aplikacji."""
        try:
            from pynput import keyboard
            keys = {f"<ctrl>+<alt>+{i + 1}": lambda n=n: self.keys.put(n)
                    for i, n in enumerate(list(PRESETS)[:9])}
            keys["<ctrl>+<alt>+0"] = lambda: self.keys.put(None)
            keyboard.GlobalHotKeys(keys).start()
        except Exception as e:
            print("Skróty globalne niedostępne:", e)

    def toggle_bypass(self):
        self.bypass.set(not self.bypass.get())
        self.engine.p["bypass"] = self.bypass.get()

    def restart(self, _=None):
        if self.stream:
            self.stop()
            self.toggle()

    def device(self, box):
        return int(box.get().split(":")[0])

    def stop(self):
        if self.stream:
            self.stream.close()
            self.stream = None
        self.engine.level = 0
        self.start_btn.config(text="Włącz zmieniacz")

    def toggle(self):
        if self.stream:
            return self.stop()
        try:
            out = self.device(self.out_box)
            channels = min(2, sd.query_devices(out)["max_output_channels"])
            self.engine.reset()
            self.stream = sd.Stream(samplerate=SR, blocksize=H, dtype="float32",
                                    device=(self.device(self.in_box), out),
                                    channels=(1, channels), callback=self.engine.callback)
            self.stream.start()
            self.start_btn.config(text="Wyłącz zmieniacz")
        except Exception as e:
            self.stop()
            messagebox.showerror("Nie udało się włączyć", f"{e}\n\nWybierz inne urządzenie.")

    def record_mine(self):
        self.stop()
        try:
            rec = sd.rec(6 * SR, samplerate=SR, channels=1, device=self.device(self.in_box))
        except Exception as e:
            return messagebox.showerror("Błąd nagrywania", str(e))
        self.my_btn.config(text="Nagrywam, mów teraz…", state="disabled")
        self.after(6300, lambda: self.finish_recording(rec))

    def finish_recording(self, rec):
        self.my_btn.config(text="1. Nagraj mój głos (6 s)", state="normal")
        try:
            self.mine = analyze(rec[:, 0].astype(float))
            self.apply_match()
        except ValueError as e:
            messagebox.showwarning("Spróbuj ponownie", str(e))

    def load_samples(self):
        paths = filedialog.askopenfilenames(filetypes=[("Dźwięk", "*.wav *.flac *.ogg *.mp3")])
        if not paths:
            return
        try:
            self.target = analyze(np.concatenate([load_audio(p) for p in paths]))
            self.apply_match()
        except Exception as e:
            messagebox.showerror("Nie udało się wczytać próbek", str(e))

    def apply_match(self):
        if not (self.mine and self.target):
            self.info.config(text="Gotowy mój głos, wczytaj próbki" if self.mine
                             else "Próbki wczytane, nagraj swój głos")
            return
        diff = self.target[1] - self.mine[1]
        diff = np.convolve(diff - diff[:400].mean(), np.ones(9) / 9, mode="same")
        self.engine.eq_log = np.clip(diff, -1.4, 1.4)  # około ±12 dB
        self.engine.match_ratio = self.target[0] / self.mine[0]
        for key, value in (("pitch", 0), ("formant", 1), ("match", 0.8)):
            self.vars[key].set(value)
        self.engine.p["mode"] = "normal"
        self.mark(None)
        self.info.config(text=f"Dopasowano: {self.mine[0]:.0f} Hz → {self.target[0]:.0f} Hz")

    def tick(self):
        while not self.keys.empty():
            name = self.keys.get()
            self.preset(name) if name else self.toggle_bypass()
        self.history = self.history[1:] + [self.engine.level]
        color = LIVE if self.stream else MUTED
        for i, (bar, level) in enumerate(zip(self.bars, self.history)):
            h = min(34, 1 + level * 220)
            self.wave.coords(bar, 8 + i * 8.9, 40 - h, 8 + i * 8.9, 40 + h)
            self.wave.itemconfig(bar, fill=color)
        self.after(50, self.tick)

    def close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
