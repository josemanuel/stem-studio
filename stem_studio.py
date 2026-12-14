#!/usr/bin/env python3
"""
Stem Studio - Gabox Mel-Band Roformer FV4 + mezclador multipista con VST3.

Instalación (en el venv de Python 3.12, además de audio-separator):
    pip install pedalboard sounddevice
Ejecutar:
    python stem_studio.py

Flujo:  Separar (overlap 8 por defecto)  ->  Mezclador (escuchar, comparar, VST3)  ->  Exportar a Reaper.
Licencia: GPL-3.0-or-later (ver LICENSE). Sin garantía.
Los VST3 se aplican OFFLINE a cada pista ("Aplicar"): luego puedes alternar original/procesado
con la casilla FX y escucharlo en la reproducción.
"""
import os
import queue
import re
import sys
import threading
import traceback

import numpy as np

DEFAULT_OVERLAP = 8

MODELS = {
    "Mel-Band Roformer | Vocals FV4 (Gabox)": "mel_band_roformer_vocals_fv4_gabox.ckpt",
    "Inst FV4 (Gabox)": "inst_Fv4.ckpt",
}
SEP_FORMATS = ["WAV", "FLAC", "MP3"]
EXPORT_FORMATS = {"WAV 32-bit float": "FLOAT", "WAV 24-bit": "PCM_24"}
AUDIO_TYPES = [("Audio", "*.wav *.mp3 *.flac *.m4a *.ogg *.aac *.wma"), ("Todos", "*.*")]

ROW_H = 78
WAVE_BG = "#1b1c20"
COLORS = ["#4aa3df", "#e8743b", "#6cc070", "#c06cd0", "#e0c341", "#d05a6e", "#5ec4c4", "#9a9aa8"]


# ======================================================================
#  Núcleo (sin GUI): carga, mezcla, FX, exportación
# ======================================================================
def load_audio(path):
    """Devuelve (float32 [N,2], sample_rate)."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        import librosa
        y, sr = librosa.load(path, sr=None, mono=False)
        data = np.atleast_2d(y).T.astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data), int(sr)


def resample(data, sr_from, sr_to):
    if sr_from == sr_to:
        return data
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr_from), int(sr_to))
    out = resample_poly(data, int(sr_to) // g, int(sr_from) // g, axis=0)
    return np.ascontiguousarray(out.astype(np.float32))


class Track:
    def __init__(self, name, path, data, color):
        self.name = name
        self.path = path
        self.original = data          # float32 [N,2]
        self.processed = None         # resultado de la cadena FX
        self.use_fx = False
        self.gain = 1.0
        self.mute = False
        self.solo = False
        self.plugins = []             # [{"path","name","obj"}]
        self.color = color
        self._env = None

    @property
    def active(self):
        if self.use_fx and self.processed is not None:
            return self.processed
        return self.original


def audible_tracks(tracks):
    any_solo = any(t.solo for t in tracks)
    return [t for t in tracks if not t.mute and (t.solo or not any_solo)]


def mix_tracks(tracks):
    """Mezcla las pistas audibles con su ganancia. Devuelve float32 [N,2] o None."""
    sel = audible_tracks(tracks)
    if not sel:
        return None
    n = max(len(t.active) for t in sel)
    mix = np.zeros((n, 2), dtype=np.float32)
    for t in sel:
        buf = t.active
        mix[: len(buf)] += buf * t.gain
    return mix


def render_chain(plugins, data, sr):
    """Aplica la cadena de plugins (offline) a data [N,2]. Devuelve [N,2]."""
    from pedalboard import Pedalboard
    board = Pedalboard(list(plugins))
    chans_first = np.ascontiguousarray(data.T, dtype=np.float32)
    out = board(chans_first, sr)
    return np.ascontiguousarray(out.T.astype(np.float32))


def write_audio(path, data, sr, subtype):
    import soundfile as sf
    if subtype != "FLOAT":
        data = np.clip(data, -1.0, 1.0)
    sf.write(path, data, sr, subtype=subtype)


def peak_db(data):
    p = float(np.max(np.abs(data))) if data.size else 0.0
    return -120.0 if p <= 1e-6 else 20.0 * np.log10(p)


def envelope(buf, width):
    n = len(buf)
    if n == 0 or width <= 0:
        return np.zeros(max(width, 0), dtype=np.float32)
    mono = np.abs(buf).max(axis=1)
    edges = np.linspace(0, n, width + 1).astype(np.int64)
    starts = np.minimum(edges[:-1], n - 1)
    return np.maximum.reduceat(mono, starts)


def scan_vst3():
    if sys.platform.startswith("win"):
        roots = [
            os.path.join(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files"), "VST3"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Common", "VST3"),
        ]
    elif sys.platform == "darwin":
        roots = ["/Library/Audio/Plug-Ins/VST3", os.path.expanduser("~/Library/Audio/Plug-Ins/VST3")]
    else:
        roots = ["/usr/lib/vst3", "/usr/local/lib/vst3", os.path.expanduser("~/.vst3")]
    found = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        for dp, dn, fn in os.walk(r):
            for d in list(dn):
                if d.lower().endswith(".vst3"):
                    found.append(os.path.join(dp, d))
                    dn.remove(d)
            for f in fn:
                if f.lower().endswith(".vst3"):
                    found.append(os.path.join(dp, f))
    return sorted(found, key=lambda p: os.path.basename(p).lower())


def fmt_time(s):
    s = max(0.0, s)
    return f"{int(s // 60):02d}:{s % 60:05.2f}"


def shorten(s, n=30):
    return s if len(s) <= n else s[: n - 1] + "…"


def safe_name(s):
    return re.sub(r'[<>:"/\\|?*]+', "_", s).strip() or "pista"


class Engine:
    """Reproducción multipista simple con sounddevice."""

    def __init__(self):
        self.sr = None
        self.tracks = []
        self.pos = 0
        self.playing = False
        self.stream = None

    @property
    def length(self):
        return max((len(t.active) for t in self.tracks), default=0)

    def _callback(self, outdata, frames, time_info, status):
        import sounddevice as sd
        tracks = self.tracks
        pos = self.pos
        mix = np.zeros((frames, 2), dtype=np.float32)
        solo = any(t.solo for t in tracks)
        for t in tracks:
            if t.mute or (solo and not t.solo):
                continue
            seg = t.active[pos:pos + frames]
            if len(seg):
                mix[: len(seg)] += seg * t.gain
        np.clip(mix, -1.0, 1.0, out=mix)
        outdata[:] = mix
        self.pos = pos + frames
        if self.pos >= self.length:
            self.playing = False
            raise sd.CallbackStop

    def play(self):
        import sounddevice as sd
        if not self.tracks or not self.sr:
            return
        self._close()
        if self.pos >= self.length:
            self.pos = 0
        self.stream = sd.OutputStream(samplerate=self.sr, channels=2, dtype="float32",
                                      callback=self._callback)
        self.playing = True
        self.stream.start()

    def _close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def pause(self):
        self.playing = False
        self._close()

    def stop(self):
        self.pause()
        self.pos = 0

    def seek(self, frac):
        n = self.length
        self.pos = int(max(0.0, min(1.0, frac)) * n)


# ======================================================================
#  GUI
# ======================================================================
import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402


class FXDialog(tk.Toplevel):
    def __init__(self, app, track):
        super().__init__(app)
        self.app, self.track = app, track
        self.title(f"Cadena VST3 - {track.name}")
        self.geometry("600x430")
        self.transient(app)

        self.found = scan_vst3()
        names = [os.path.splitext(os.path.basename(p))[0] for p in self.found]

        top = ttk.Frame(self)
        top.pack(fill="x", padx=10, pady=8)
        self.combo = ttk.Combobox(top, values=names, state="readonly")
        self.combo.pack(side="left", fill="x", expand=True)
        if names:
            self.combo.current(0)
        ttk.Button(top, text="Añadir", command=self.add_from_combo).pack(side="left", padx=4)
        ttk.Button(top, text="Archivo…", command=self.add_file).pack(side="left")
        ttk.Button(top, text="Carpeta .vst3…", command=self.add_dir).pack(side="left", padx=4)

        if not names:
            ttk.Label(self, foreground="#a60",
                      text="No se encontraron VST3 en las rutas estándar. Usa «Archivo…» o «Carpeta .vst3…».").pack(
                anchor="w", padx=10)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, padx=10, pady=6)
        self.lb = tk.Listbox(mid, exportselection=False)
        self.lb.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(mid)
        side.pack(side="left", fill="y", padx=8)
        for text, cmd in [("Abrir editor", self.open_editor), ("Subir", lambda: self.move(-1)),
                          ("Bajar", lambda: self.move(1)), ("Quitar", self.remove)]:
            ttk.Button(side, text=text, command=cmd).pack(fill="x", pady=2)

        ttk.Label(self, wraplength=570, foreground="#666",
                  text="El editor del plugin bloquea esta ventana mientras está abierto. "
                       "Ajusta los parámetros, ciérralo y pulsa «Aplicar a la pista» (render offline).").pack(
            anchor="w", padx=10)

        bot = ttk.Frame(self)
        bot.pack(fill="x", padx=10, pady=10)
        ttk.Button(bot, text="Aplicar a la pista", command=self.apply).pack(side="left")
        ttk.Button(bot, text="Quitar FX renderizado", command=self.clear_render).pack(side="left", padx=6)
        ttk.Button(bot, text="Cerrar", command=self.destroy).pack(side="right")
        self.refresh()

    def refresh(self):
        self.lb.delete(0, "end")
        for i, p in enumerate(self.track.plugins, 1):
            self.lb.insert("end", f"{i}. {p['name']}")

    def _load(self, path):
        try:
            import pedalboard
            obj = pedalboard.load_plugin(path, initialization_timeout=30.0)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("No se pudo cargar el plugin", f"{path}\n\n{e}", parent=self)
            return
        name = getattr(obj, "name", "") or os.path.splitext(os.path.basename(path))[0]
        self.track.plugins.append({"path": path, "name": name, "obj": obj})
        self.refresh()

    def add_from_combo(self):
        i = self.combo.current()
        if i >= 0:
            self._load(self.found[i])

    def add_file(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("VST3", "*.vst3"), ("Todos", "*.*")])
        if p:
            self._load(p)

    def add_dir(self):
        p = filedialog.askdirectory(parent=self, title="Selecciona la carpeta .vst3")
        if p:
            self._load(p)

    def _sel(self):
        s = self.lb.curselection()
        return s[0] if s else None

    def open_editor(self):
        i = self._sel()
        if i is None:
            return
        try:
            self.track.plugins[i]["obj"].show_editor()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Editor", str(e), parent=self)

    def move(self, d):
        i = self._sel()
        if i is None:
            return
        j = i + d
        pl = self.track.plugins
        if 0 <= j < len(pl):
            pl[i], pl[j] = pl[j], pl[i]
            self.refresh()
            self.lb.selection_set(j)

    def remove(self):
        i = self._sel()
        if i is not None:
            del self.track.plugins[i]
            self.refresh()

    def apply(self):
        if not self.track.plugins:
            messagebox.showinfo("Sin plugins", "Añade al menos un VST3.", parent=self)
            return
        self.app.render_fx(self.track)
        self.destroy()

    def clear_render(self):
        self.track.processed = None
        self.track.use_fx = False
        self.app.rebuild_rows()
        self.destroy()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stem Studio · Gabox Mel-Band Roformer FV4")
        self.geometry("1100x700")
        self.minsize(900, 520)

        self.q = queue.Queue()
        self.engine = Engine()
        self.rows = []
        self.color_i = 0
        self.busy = False

        # separación
        self.files = []
        self.separator = None
        self.loaded_key = None
        self.model_var = tk.StringVar(value=list(MODELS)[0])
        self.overlap_var = tk.IntVar(value=DEFAULT_OVERLAP)
        self.format_var = tk.StringVar(value="WAV")
        self.outdir_var = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "Separated"))
        self.autoload_var = tk.BooleanVar(value=True)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.sep_tab = ttk.Frame(self.nb)
        self.mix_tab = ttk.Frame(self.nb)
        self.nb.add(self.sep_tab, text="  Separar  ")
        self.nb.add(self.mix_tab, text="  Mezclador  ")
        self._build_sep()
        self._build_mixer()

        self.status = tk.StringVar(value="Listo.")
        ttk.Label(self, textvariable=self.status, anchor="w", relief="sunken").pack(fill="x", side="bottom")

        self.bind_all("<space>", self._space)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self._poll)
        self.after(40, self._tick)

    # ------------------------------------------------------------ Separar
    def _build_sep(self):
        pad = {"padx": 10, "pady": 4}
        main = ttk.Frame(self.sep_tab)
        main.pack(fill="both", expand=True, padx=8, pady=8)

        ttk.Label(main, text="Archivos de entrada").pack(anchor="w", **pad)
        fr = ttk.Frame(main)
        fr.pack(fill="both", expand=True, **pad)
        self.listbox = tk.Listbox(fr, selectmode="extended", height=6)
        sb = ttk.Scrollbar(fr, command=self.listbox.yview)
        self.listbox.config(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        b = ttk.Frame(main)
        b.pack(fill="x", **pad)
        ttk.Button(b, text="Añadir archivos…", command=self.add_files).pack(side="left")
        ttk.Button(b, text="Quitar selección", command=self.remove_selected).pack(side="left", padx=6)
        ttk.Button(b, text="Vaciar", command=self.clear_files).pack(side="left")

        box = ttk.LabelFrame(main, text="Ajustes")
        box.pack(fill="x", **pad)
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="Modelo").grid(row=0, column=0, sticky="w", padx=8, pady=4)
        ttk.Combobox(box, textvariable=self.model_var, values=list(MODELS), state="readonly").grid(
            row=0, column=1, columnspan=3, sticky="ew", padx=8)
        ttk.Label(box, text="Overlap").grid(row=1, column=0, sticky="w", padx=8, pady=4)
        ttk.Spinbox(box, from_=2, to=50, textvariable=self.overlap_var, width=6).grid(
            row=1, column=1, sticky="w", padx=8)
        ttk.Button(box, text="Restablecer a 8", command=lambda: self.overlap_var.set(DEFAULT_OVERLAP)).grid(
            row=1, column=2, sticky="w")
        ttk.Label(box, text="Formato").grid(row=2, column=0, sticky="w", padx=8, pady=4)
        ttk.Combobox(box, textvariable=self.format_var, values=SEP_FORMATS, state="readonly", width=8).grid(
            row=2, column=1, sticky="w", padx=8)
        ttk.Label(box, text="Carpeta de salida").grid(row=3, column=0, sticky="w", padx=8, pady=4)
        ttk.Entry(box, textvariable=self.outdir_var).grid(row=3, column=1, columnspan=2, sticky="ew", padx=8)
        ttk.Button(box, text="Examinar…", command=self.pick_outdir).grid(row=3, column=3, padx=8)
        ttk.Checkbutton(box, text="Cargar resultado en el mezclador al terminar",
                        variable=self.autoload_var).grid(row=4, column=0, columnspan=4, sticky="w", padx=8, pady=4)

        self.run_btn = ttk.Button(main, text="Separar", command=self.start_sep)
        self.run_btn.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(main, mode="determinate")
        self.progress.pack(fill="x", **pad)

    def add_files(self):
        for p in filedialog.askopenfilenames(filetypes=AUDIO_TYPES):
            if p not in self.files:
                self.files.append(p)
                self.listbox.insert("end", p)

    def remove_selected(self):
        for i in reversed(self.listbox.curselection()):
            self.listbox.delete(i)
            del self.files[i]

    def clear_files(self):
        self.listbox.delete(0, "end")
        self.files.clear()

    def pick_outdir(self):
        d = filedialog.askdirectory()
        if d:
            self.outdir_var.set(d)

    def start_sep(self):
        if self.busy:
            return
        if not self.files:
            messagebox.showinfo("Sin archivos", "Añade al menos un archivo de audio.")
            return
        try:
            overlap = int(self.overlap_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Overlap", "El overlap debe ser un número entero.")
            return
        if not 2 <= overlap <= 50:
            messagebox.showerror("Overlap", "El overlap debe estar entre 2 y 50.")
            return
        cfg = dict(files=list(self.files), model=MODELS[self.model_var.get()], overlap=overlap,
                   fmt=self.format_var.get(), outdir=self.outdir_var.get(), autoload=self.autoload_var.get())
        os.makedirs(cfg["outdir"], exist_ok=True)
        self.busy = True
        self.run_btn.config(state="disabled")
        self.progress.config(value=0, maximum=len(cfg["files"]))
        threading.Thread(target=self._sep_work, args=(cfg,), daemon=True).start()

    def _sep_work(self, cfg):
        try:
            from audio_separator.separator import Separator
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", f"No se pudo importar audio-separator.\n\n{type(e).__name__}: {e}\n\n"
                                 f"Python en uso: {sys.executable}"))
            return
        try:
            key = (cfg["model"], cfg["overlap"], cfg["fmt"], cfg["outdir"])
            if self.loaded_key != key:
                self.q.put(("status", f"Cargando {cfg['model']} (se descarga la primera vez)…"))
                self.separator = Separator(
                    output_dir=cfg["outdir"], output_format=cfg["fmt"],
                    mdxc_params={"segment_size": 256, "override_model_segment_size": False,
                                 "batch_size": 1, "overlap": cfg["overlap"], "pitch_shift": 0})
                self.separator.load_model(model_filename=cfg["model"])
                self.loaded_key = key
            produced = []
            for i, f in enumerate(cfg["files"], 1):
                self.q.put(("status", f"[{i}/{len(cfg['files'])}] Separando {os.path.basename(f)}…"))
                outs = self.separator.separate(f) or []
                for o in outs:
                    for cand in (o, os.path.join(cfg["outdir"], o),
                                 os.path.join(cfg["outdir"], os.path.basename(o))):
                        if os.path.isfile(cand):
                            produced.append(os.path.abspath(cand))
                            break
                self.q.put(("progress", i))
            self.q.put(("sep_done", (cfg["outdir"], produced, cfg["autoload"])))
        except Exception as e:  # noqa: BLE001
            self.loaded_key = None
            self.q.put(("error", f"{e}\n\n{traceback.format_exc()[-1500:]}"))

    # ---------------------------------------------------------- Mezclador
    def _build_mixer(self):
        bar = ttk.Frame(self.mix_tab)
        bar.pack(fill="x", padx=8, pady=6)
        ttk.Button(bar, text="Añadir pista…", command=self.add_tracks_dialog).pack(side="left")
        self.play_btn = ttk.Button(bar, text="▶ Play", width=9, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=(14, 2))
        ttk.Button(bar, text="■ Stop", width=8, command=self.stop).pack(side="left")
        self.time_var = tk.StringVar(value="00:00.00 / 00:00.00")
        ttk.Label(bar, textvariable=self.time_var, font=("Consolas", 11)).pack(side="left", padx=14)

        self.export_fmt = tk.StringVar(value=list(EXPORT_FORMATS)[0])
        ttk.Button(bar, text="Exportar mezcla…", command=self.export_mix).pack(side="right")
        ttk.Button(bar, text="Exportar stems…", command=self.export_stems).pack(side="right", padx=6)
        ttk.Combobox(bar, textvariable=self.export_fmt, values=list(EXPORT_FORMATS), state="readonly",
                     width=16).pack(side="right")
        ttk.Label(bar, text="Exportar como:").pack(side="right", padx=4)

        self.rows_frame = ttk.Frame(self.mix_tab)
        self.rows_frame.pack(fill="both", expand=True, padx=8)
        self.empty_lbl = ttk.Label(self.rows_frame, foreground="#777",
                                   text="Sin pistas. Separa un archivo o usa «Añadir pista…».")
        self.empty_lbl.pack(pady=40)

    def add_tracks_dialog(self):
        paths = filedialog.askopenfilenames(filetypes=AUDIO_TYPES)
        if paths:
            self.load_tracks(list(paths))

    def load_tracks(self, paths):
        self.status.set(f"Cargando {len(paths)} pista(s)…")
        target = self.engine.sr
        threading.Thread(target=self._load_work, args=(paths, target), daemon=True).start()

    def _load_work(self, paths, target):
        for p in paths:
            try:
                data, sr = load_audio(p)
                if target is None:
                    target = sr
                data = resample(data, sr, target)
                self.q.put(("loaded", (p, data, target)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"No se pudo cargar {p}\n\n{e}"))

    def _track_name(self, path):
        base = os.path.splitext(os.path.basename(path))[0]
        m = re.search(r"\(([^)]+)\)", base)
        song = base.split("_(")[0] if m else base
        return f"{m.group(1)} · {song}" if m else base

    def _on_loaded(self, path, data, sr):
        if self.engine.sr is None:
            self.engine.sr = sr
        elif sr != self.engine.sr:
            data = resample(data, sr, self.engine.sr)
        t = Track(self._track_name(path), path, data, COLORS[self.color_i % len(COLORS)])
        self.color_i += 1
        self.engine.tracks = self.engine.tracks + [t]
        self.rebuild_rows()
        self.status.set(f"Pista cargada: {t.name}")

    def remove_track(self, track):
        self.engine.tracks = [t for t in self.engine.tracks if t is not track]
        if not self.engine.tracks:
            self.engine.stop()
            self.engine.sr = None
        self.rebuild_rows()

    def rebuild_rows(self):
        for w in self.rows_frame.winfo_children():
            w.destroy()
        self.rows = []
        tracks = self.engine.tracks
        if not tracks:
            self.empty_lbl = ttk.Label(self.rows_frame, foreground="#777",
                                       text="Sin pistas. Separa un archivo o usa «Añadir pista…».")
            self.empty_lbl.pack(pady=40)
            return
        self.rows_frame.columnconfigure(1, weight=1)
        for r, t in enumerate(tracks):
            self.rows_frame.rowconfigure(r, weight=1, minsize=ROW_H + 8)
            left = ttk.Frame(self.rows_frame, width=250)
            left.grid(row=r, column=0, sticky="nsew", padx=(0, 8), pady=3)
            left.grid_propagate(False)

            head = ttk.Frame(left)
            head.pack(fill="x")
            ttk.Label(head, text=shorten(t.name, 28), font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Button(head, text="✕", width=2, command=lambda tt=t: self.remove_track(tt)).pack(side="right")

            ctl = ttk.Frame(left)
            ctl.pack(fill="x", pady=2)
            mv, sv, fv = tk.BooleanVar(value=t.mute), tk.BooleanVar(value=t.solo), tk.BooleanVar(value=t.use_fx)
            row = {"track": t}
            tk.Checkbutton(ctl, text="M", variable=mv, indicatoron=False, width=3,
                           command=lambda tt=t, v=mv, rw=row: self._set(tt, "mute", v.get(), rw)).pack(side="left")
            tk.Checkbutton(ctl, text="S", variable=sv, indicatoron=False, width=3,
                           command=lambda tt=t, v=sv, rw=row: self._set(tt, "solo", v.get(), rw)).pack(
                side="left", padx=2)
            fx_chk = tk.Checkbutton(ctl, text="FX", variable=fv, indicatoron=False, width=4,
                                    state="normal" if t.processed is not None else "disabled",
                                    command=lambda tt=t, v=fv, rw=row: self._set(tt, "use_fx", v.get(), rw))
            fx_chk.pack(side="left", padx=2)
            ttk.Button(ctl, text="VST3…" + ("•" if t.processed is not None else ""), width=8,
                       command=lambda tt=t: FXDialog(self, tt)).pack(side="left", padx=2)

            vol = ttk.Frame(left)
            vol.pack(fill="x")
            vl = ttk.Label(vol, text=f"{int(t.gain * 100)}%", width=5)
            vl.pack(side="right")
            ttk.Scale(vol, from_=0, to=150, value=t.gain * 100,
                      command=lambda val, tt=t, lbl=vl: self._set_gain(tt, float(val), lbl)).pack(
                side="left", fill="x", expand=True)

            c = tk.Canvas(self.rows_frame, height=ROW_H, bg=WAVE_BG, highlightthickness=0)
            c.grid(row=r, column=1, sticky="nsew", pady=3)
            row["canvas"] = c
            c.bind("<Configure>", lambda e, rw=row: self._draw_row(rw))
            c.bind("<Button-1>", lambda e, cv=c: self._seek_click(e, cv))
            c.bind("<B1-Motion>", lambda e, cv=c: self._seek_click(e, cv))
            self.rows.append(row)

    def _set(self, track, attr, value, row):
        setattr(track, attr, bool(value))
        for rw in self.rows:  # mute/solo cambian el aspecto de todas las pistas
            self._draw_row(rw)

    def _set_gain(self, track, val, lbl):
        track.gain = val / 100.0
        lbl.config(text=f"{int(val)}%")

    def _draw_row(self, row):
        c, t = row["canvas"], row["track"]
        w = c.winfo_width()
        if w < 4:
            return
        c.delete("all")
        h = ROW_H
        buf = t.active
        env = envelope(buf, w)
        scale, mid = 0.46 * h, h / 2
        solo_any = any(x.solo for x in self.engine.tracks)
        dim = t.mute or (solo_any and not t.solo)
        color = "#55575f" if dim else t.color
        top = []
        bot = []
        for x, v in enumerate(env):
            v = min(float(v), 1.0)
            top += [x, mid - v * scale]
            bot = [x, mid + v * scale] + bot
        c.create_line(0, mid, w, mid, fill="#2c2e35")
        c.create_polygon(top + bot, fill=color, outline="")
        c.create_line(0, 0, 0, h, fill="#ffffff", tags="playhead")

    def _seek_click(self, event, canvas):
        w = max(canvas.winfo_width(), 1)
        self.engine.seek(event.x / w)

    # ---------------------------------------------------------- Transporte
    def toggle_play(self):
        if not self.engine.tracks:
            return
        try:
            if self.engine.playing:
                self.engine.pause()
            else:
                self.engine.play()
        except Exception as e:  # noqa: BLE001
            self.engine.playing = False
            messagebox.showerror("Audio", f"No se pudo iniciar la reproducción.\n\n{e}\n\n"
                                          "¿Está instalado sounddevice? (pip install sounddevice)")

    def stop(self):
        self.engine.stop()

    def _space(self, _e):
        f = self.focus_get()
        if isinstance(f, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox, tk.Listbox)):
            return
        if self.nb.index(self.nb.select()) == 1:
            self.toggle_play()

    def _tick(self):
        e = self.engine
        n = e.length
        frac = (e.pos / n) if n else 0.0
        frac = min(frac, 1.0)
        if e.sr and n:
            self.time_var.set(f"{fmt_time(e.pos / e.sr)} / {fmt_time(n / e.sr)}")
        else:
            self.time_var.set("00:00.00 / 00:00.00")
        for row in self.rows:
            c = row["canvas"]
            x = frac * c.winfo_width()
            c.coords("playhead", x, 0, x, ROW_H)
        self.play_btn.config(text="⏸ Pausa" if e.playing else "▶ Play")
        self.after(40, self._tick)

    # ---------------------------------------------------------------- FX
    def render_fx(self, track):
        if self.busy:
            messagebox.showinfo("Ocupado", "Hay otra tarea en curso.")
            return
        self.busy = True
        self.status.set(f"Aplicando VST3 a «{track.name}»…")
        plugins = [p["obj"] for p in track.plugins]
        sr = self.engine.sr

        def work():
            try:
                out = render_chain(plugins, track.original, sr)
                self.q.put(("fx_done", (track, out)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"Error al aplicar los VST3:\n{e}\n\n{traceback.format_exc()[-1200:]}"))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ Exportar
    def export_stems(self):
        tracks = self.engine.tracks
        if not tracks:
            return
        d = filedialog.askdirectory(title="Carpeta de destino para los stems")
        if not d:
            return
        sub, sr = EXPORT_FORMATS[self.export_fmt.get()], self.engine.sr
        jobs = [(t.name, t.active, t.use_fx and t.processed is not None) for t in tracks]
        self.status.set("Exportando stems…")

        def work():
            try:
                for name, buf, fx in jobs:
                    base = safe_name(name) + ("_fx" if fx else "")
                    p, k = os.path.join(d, base + ".wav"), 1
                    while os.path.exists(p):
                        k += 1
                        p = os.path.join(d, f"{base}_{k}.wav")
                    write_audio(p, buf, sr, sub)
                self.q.put(("info", f"{len(jobs)} stems exportados en {d}"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"Error al exportar:\n{e}"))

        threading.Thread(target=work, daemon=True).start()

    def export_mix(self):
        mix = mix_tracks(self.engine.tracks)
        if mix is None:
            messagebox.showinfo("Mezcla vacía", "No hay pistas audibles (revisa mute/solo).")
            return
        p = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                                         initialfile="mezcla.wav")
        if not p:
            return
        sub, sr = EXPORT_FORMATS[self.export_fmt.get()], self.engine.sr
        db = peak_db(mix)

        def work():
            try:
                write_audio(p, mix, sr, sub)
                warn = "  ⚠ pico por encima de 0 dBFS (usa 32-bit float o baja los faders)" if db > 0 else ""
                self.q.put(("info", f"Mezcla exportada: {p} (pico {db:.1f} dBFS){warn}"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"Error al exportar:\n{e}"))

        self.status.set("Exportando mezcla…")
        threading.Thread(target=work, daemon=True).start()

    # --------------------------------------------------------------- Cola
    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "status":
                    self.status.set(val)
                elif kind == "progress":
                    self.progress.config(value=val)
                elif kind == "sep_done":
                    outdir, produced, autoload = val
                    self.busy = False
                    self.run_btn.config(state="normal")
                    self.status.set(f"Separación completada. Salida: {outdir}")
                    if autoload and produced:
                        self.nb.select(self.mix_tab)
                        self.load_tracks(produced)
                elif kind == "loaded":
                    self._on_loaded(*val)
                elif kind == "fx_done":
                    track, out = val
                    track.processed = out
                    track.use_fx = True
                    self.busy = False
                    self.rebuild_rows()
                    self.status.set(f"VST3 aplicados a «{track.name}». Casilla FX = original/procesado.")
                elif kind == "info":
                    self.status.set(val)
                elif kind == "error":
                    self.busy = False
                    self.run_btn.config(state="normal")
                    self.status.set("Error.")
                    messagebox.showerror("Error", val)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _close(self):
        self.engine.stop()
        self.destroy()


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    App().mainloop()
