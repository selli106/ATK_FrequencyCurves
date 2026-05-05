
import os
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import urllib.request
from io import BytesIO
from PIL import Image, ImageTk
import csv
import math

# ── ATK S3 ID map (add more as needed) ────────────────────────────────────────
ATK_ID_MAP = {
    "Audio-Technica_AT2020": "5cbe3c390cb5fc442a459b82",
    "Audio-Technica_AT2035": "5cbe3c540cb5fcf8b8459b83",
    "Audio-Technica_AT2050": "5cbe3c660cb5fc0cfe459b84",
    "Audio-Technica_AT4033A": "5cbe3c7e0cb5fcee7e459b85",
    "Audio-Technica_AT4040": "5cbe3c900cb5fc2223459b86",
    "Audio-Technica_AT4047-MP": "5cbe3caf0cb5fc7efb459b87",
    "Audio-Technica_AT4047-SV": "5cbe3ccb0cb5fc0e1b459b88",
    "Audio-Technica_AT4050": "5cbe3d0a0cb5fc66c3459b89",
    "Audio-Technica_AT4060A": "5cbe3d1d0cb5fc103a459b8a",
    "Audio-Technica_AT5040": "5c428a076b9a620a77f7e097",
    "Audio-Technica_AT5045": "5cbe3d330cb5fc8983459b8b",
    "Audio-Technica_AT5047": "5cbe3d490cb5fc7cdd459b8c",
    "LEWITT_LCT_240_PRO": "5cbe47040cb5fce7cf459bc3",
    "LEWITT_LCT_440_PURE": "5cbe471c0cb5fcf54c459bc4",
    "LEWITT_LCT_441_FLEX": "5cbe472c0cb5fc3fae459bc5",
    "LEWITT_LCT_540_S": "5cbe47400cb5fc010d459bc6",
    "LEWITT_LCT_840": "5cbe474d0cb5fc63ac459bc7",
    "LEWITT_LCT_940_FET": "5cbe475e0cb5fc64d2459bc8",
    "LEWITT_LCT_940_Middle": "5cbe486a0cb5fc050e459bcc",
    "LEWITT_LCT_940_Tube": "5cbe49b10cb5fc00c8459bd1",
    "Schoeps_V4_U": "5c449fb76b9a626d89f7e0a0",
    "Sennheiser_MK_4": "5cbe99120cb5fcf3cb459c0d",
    "Sennheiser_MK_8": "5cbe99240cb5fc0aa0459c0e",
    "Shure_SM58": "5cbe99e70cb5fc99a1459c15",
    "Warm_Audio_WA-14": "5cbe9e8a0cb5fc90cf459c37",
    "Warm_Audio_WA-251": "5cbe9ed00cb5fcd681459c3b",
    "Warm_Audio_WA-47": "5cbe9e9e0cb5fcb1e8459c38",
    "Warm_Audio_WA-47jr": "5cbe9eae0cb5fc49fa459c39",
    "Warm_Audio_WA-87": "5cbe9ebf0cb5fca217459c3a",
}


# ── Mic Matcher Core Logic (from mic matcher.py) ───────────────────────────────
PREAMP_GAIN = "+0.0"
PREAMP_PHANTOM = "OFF"
PREAMP_OTHER = "0"

def detect_shelves(freqs, diff_raw):
    low = [d for f, d in zip(freqs, diff_raw) if f < 120]
    mid = [d for f, d in zip(freqs, diff_raw) if 300 < f < 1000]
    high = [d for f, d in zip(freqs, diff_raw) if f > 8000]
    mid2 = [d for f, d in zip(freqs, diff_raw) if 1000 < f < 4000]
    use_low_shelf = False
    use_high_shelf = False
    low_avg = sum(low)/len(low) if low else 0
    mid_avg = sum(mid)/len(mid) if mid else 0
    high_avg = sum(high)/len(high) if high else 0
    mid2_avg = sum(mid2)/len(mid2) if mid2 else 0
    if abs(low_avg - mid_avg) > 3:
        use_low_shelf = True
    if abs(high_avg - mid2_avg) > 3:
        use_high_shelf = True
    return use_low_shelf, use_high_shelf, low_avg - mid_avg, high_avg - mid2_avg

def interpolate_log(x_target, x_data, y_data):
    log_x = [math.log10(x) for x in x_data]
    log_target = math.log10(x_target)
    if log_target <= log_x[0]: return y_data[0]
    if log_target >= log_x[-1]: return y_data[-1]
    for i in range(len(log_x)-1):
        if log_x[i] <= log_target <= log_x[i+1]:
            t = (log_target - log_x[i]) / (log_x[i+1] - log_x[i])
            return y_data[i] + t * (y_data[i+1] - y_data[i])
    return 0

def smooth_log(freqs, dbs, width=0.05):
    out = []
    for f in freqs:
        acc, wsum = 0, 0
        for f2, d2 in zip(freqs, dbs):
            dist = abs(math.log10(f) - math.log10(f2))
            w = math.exp(-(dist**2)/(2*width**2))
            acc += d2 * w
            wsum += w
        out.append(acc/wsum if wsum else 0)
    return out

def bell_response(f, f0, gain, Q):
    return gain / (1 + ((math.log10(f/f0)*Q*2)**2))

def error_weight(f):
    # Strongly reduce low end influence
    if f < 80: return 0.3
    if f < 150: return 0.5
    if f < 200: return 0.7
    if f > 10000: return 0.6
    return 1.0

def fit_peq(freqs, diff, bands=4, min_octave_dist=0.5):
    # Classic largest-error PEQ placement with minimum distance between bands
    residual = list(diff)
    filters = []
    used_freqs = []
    for _ in range(bands):
        # Exclude regions too close to existing bands
        valid_idxs = []
        for i, f in enumerate(freqs):
            if 60 <= f <= 12000:
                if all(abs(math.log2(f/fc)) >= min_octave_dist for fc in used_freqs):
                    valid_idxs.append(i)
        if not valid_idxs:
            break
        idx = max(valid_idxs, key=lambda i: abs(residual[i]))
        f0 = freqs[idx]
        err = residual[idx]
        best = None
        best_error = float('inf')
        for Q in [0.5, 1, 2, 4, 6]:
            gain = max(-9, min(9, err))
            new_res = []
            total_error = 0
            for f, r in zip(freqs, residual):
                resp = bell_response(f, f0, gain, Q)
                new_r = r - resp
                new_res.append(new_r)
                total_error += abs(new_r) * error_weight(f)
            if total_error < best_error:
                best_error = total_error
                best = (f0, gain, Q, new_res)
        if best:
            f0, gain, Q, residual = best
            filters.append((f0, gain, Q))
            used_freqs.append(f0)
    return filters, residual

def format_freq(f):
    if f >= 1000:
        return f"{round(f/1000,2)}k".replace(".0k","k")
    return f"{int(f)}"

def run_matcher(src_tuple, tgt_tuple, show_plot=True):
    # src_tuple and tgt_tuple are (brand, model, s3id)
    # Load curves from master CSV
    def get_curve(mic_tuple):
        brand, model, s3id = mic_tuple
        df = get_master_df()
        mic_df = df[(df['brand'] == brand) & (df['model'] == model) & (df['S3 ID'] == s3id)]
        freqs = mic_df['frequency_hz'].values
        dbs = mic_df['db'].values
        return np.array(freqs), np.array(dbs)

    sf, sd = get_curve(src_tuple)
    tf, td = get_curve(tgt_tuple)

    # ---------- Stage 1: RAW DIFF ----------
    freqs = [20 * (1.1**i) for i in range(75)]
    diff_raw = []
    for f in freqs:
        d = interpolate_log(f, tf, td) - interpolate_log(f, sf, sd)
        diff_raw.append(d)

    # ---------- GEQ ----------
    geq_freqs = [20,25,31.5,40,50,63,80,100,125,160,200,250,315,400,500,
                 630,800,1000,1250,1600,2000,2500,3150,4000,5000,6300,
                 8000,10000,12500,16000,20000]
    geq = []
    for f in geq_freqs:
        val = interpolate_log(f, freqs, diff_raw)
        geq.append(round(val*2)/2)
    geq_smooth = []
    for i in range(len(geq)):
        n = geq[max(0,i-1):min(len(geq),i+2)]
        geq_smooth.append(sum(n)/len(n))

    # ---------- PEQ ----------
    diff_smooth = smooth_log(freqs, diff_raw, width=0.05)
    use_low_shelf, use_high_shelf, low_gain, high_gain = detect_shelves(freqs, diff_raw)
    filters = []
    shelf_params = {}
    bands_left = 4
    low_band_used = False
    # Only allow one band (shelf or PEQ) below 150 Hz
    if use_low_shelf:
        # Clamp gain and Q for shelf
        shelf_gain = max(-3, min(3, low_gain))
        filters.append((120, shelf_gain, 0.7, 'LShv'))
        shelf_params['low'] = (120, shelf_gain, 0.7)
        bands_left -= 1
        low_band_used = True
    if use_high_shelf:
        shelf_params['high'] = (10000, max(-9, min(9, high_gain)), 0.7)
        bands_left -= 1
    peq_filters, residual = fit_peq(freqs, diff_smooth, bands=bands_left)
    for f0, g, Q in peq_filters:
        # If this PEQ is below 150 Hz and a low shelf is already used, skip it
        if f0 < 150 and low_band_used:
            continue
        # If this PEQ is below 150 Hz and no low shelf, mark as used and clamp gain/Q
        if f0 < 150:
            g = max(-3, min(3, g))
            Q = min(Q, 1.0)
            low_band_used = True
        filters.append((f0, g, Q, 'PEQ'))
    if use_high_shelf:
        filters.append((10000, max(-9, min(9, high_gain)), 0.7, 'HShv'))

    # ---------- EXPORT ----------
    # Use brand_model_s3id for filenames
    def tuple_to_name(t):
        return f"{t[0]}_{t[1]}_{t[2]}".replace(" ","_")
    base = f"{tuple_to_name(src_tuple)}_TO_{tuple_to_name(tgt_tuple)}"
    # GEQ
    with open(base + ".efx", "w") as f:
        f.write("type GEQ2\n")
        f.write("par " + " ".join(str(x) for x in geq_smooth + [0.0] + geq_smooth + [0.0]))
    # PEQ
    lines = ["#4.0#"]
    lines.append(f"/preamp {PREAMP_GAIN} {PREAMP_PHANTOM} OFF 80 {PREAMP_OTHER}")
    lines.append("/eq ON")
    # Add high-pass filter (low cut) in HA section (e.g., 80 Hz)
    lines.append("/ha hpf ON 80")
    for i, (f0, g, Q, mode) in enumerate(filters):
        lines.append(f"/eq/{i+1} {mode} {format_freq(f0)} {round(g,2)} {round(Q,2)}")
    with open(base + ".chn", "w") as f:
        f.write("\n".join(lines))
    if show_plot:
        plt.figure()
        plt.plot(freqs, diff_raw, label="Raw Diff")
        plt.plot(freqs, diff_smooth, label="Smoothed Diff")
        plt.title("Matching Curve (Target - Source)")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("dB")
        plt.xscale('log')
        plt.legend()
        plt.show()
    return base + ".efx", base + ".chn"


MASTER_CSV = 'Master_Microphone_Frequency_Data.csv'
_MASTER_DF_CACHE = None


def get_master_df():
    global _MASTER_DF_CACHE
    if _MASTER_DF_CACHE is None:
        _MASTER_DF_CACHE = pd.read_csv(MASTER_CSV)
    return _MASTER_DF_CACHE

def get_mic_list():
    df = get_master_df()
    # Drop duplicates for unique mics
    mics = df[['brand', 'model', 'S3 ID']].drop_duplicates()
    # Return as list of tuples
    return [ (row['brand'], row['model'], row['S3 ID']) for _, row in mics.iterrows() ]

def display_name(mic_tuple):
    brand, model, s3id = mic_tuple
    return f"{brand} {model}"

def load_curve(mic_tuple):
    brand, model, s3id = mic_tuple
    df = get_master_df()
    mic_df = df[(df['brand'] == brand) & (df['model'] == model) & (df['S3 ID'] == s3id)]
    freqs = mic_df['frequency_hz'].values
    dbs = mic_df['db'].values
    return np.array(freqs), np.array(dbs)

def fetch_mic_image_data(mic_tuple):
    """Fetch mic photo from ATK S3 using S3 ID as PIL image."""
    brand, model, s3id = mic_tuple
    if not s3id or not isinstance(s3id, str):
        return None
    url = f"https://atk-files-production.s3.amazonaws.com/gear/{s3id}/photo"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
        img = Image.open(BytesIO(data)).convert('RGBA')
        img.thumbnail((60, 100))
        return img
    except Exception:
        return None

# ── Colours / fonts ────────────────────────────────────────────────────────────
BG       = "#0e1620"
PANEL    = "#151f2e"
ACCENT   = "#4fc3c3"
ACCENT2  = "#f06449"
TEXT     = "#e8edf2"
MUTED    = "#7a8a9a"
BORDER   = "#1e2d3d"

FONT_TITLE  = ("Courier New", 13, "bold")
FONT_LABEL  = ("Courier New", 9)
FONT_COMBO  = ("Courier New", 10)
FONT_BTN    = ("Courier New", 11, "bold")
FONT_STATUS = ("Courier New", 8)


# ── Main application ───────────────────────────────────────────────────────────

class MicMatcherGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mic Matcher  //  ATK")
        self.configure(bg=BG)
        self.resizable(True, True)

        self._src_img = None
        self._tgt_img = None
        self._all_mics = []
        self._src_items = []
        self._tgt_items = []
        self._image_cache = {}
        self._slot_images = {}
        self._pending_image_token = {}
        self._is_busy = False

        self._build_ui()
        self._refresh_files()

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top bar ────────────────────────────────────────────────────────────
        top = tk.Frame(self, bg=PANEL, height=44)
        top.pack(fill='x', side='top')
        tk.Label(top, text="◈  MIC  MATCHER", font=FONT_TITLE,
                 fg=ACCENT, bg=PANEL, pady=10).pack(side='left', padx=18)
        self.status_lbl = tk.Label(top, text="ready", font=FONT_STATUS,
                                   fg=MUTED, bg=PANEL)
        self.status_lbl.pack(side='right', padx=16)

        # ── Main horizontal split ──────────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill='both', expand=True, padx=0, pady=0)

        # Left control panel
        ctrl = tk.Frame(body, bg=PANEL, width=260)
        ctrl.pack(side='left', fill='y', padx=0, pady=0)
        ctrl.pack_propagate(False)
        self._build_controls(ctrl)

        # Right plot panel
        plot_frame = tk.Frame(body, bg=BG)
        plot_frame.pack(side='left', fill='both', expand=True)
        self._build_plot(plot_frame)

    def _build_controls(self, parent):
        pad = dict(padx=16, pady=0)

        # ── Source section ─────────────────────────────────────────────────────
        tk.Label(parent, text="SOURCE MIC", font=FONT_LABEL,
                 fg=ACCENT, bg=PANEL).pack(anchor='w', padx=16, pady=(20, 4))

        self.src_var = tk.StringVar()
        self.src_filter_var = tk.StringVar()
        src_filter = tk.Entry(parent, textvariable=self.src_filter_var, font=FONT_STATUS,
                      bg=BG, fg=TEXT, insertbackground=TEXT, relief='flat')
        src_filter.pack(fill='x', padx=16, pady=(0, 4))
        self.src_filter_var.trace_add('write', lambda *_: self._apply_filters())

        self.src_listbox, src_frame = self._make_listbox(parent)
        src_frame.pack(fill='x', padx=16)
        self.src_listbox.bind('<<ListboxSelect>>', self._on_src_select)

        self.src_img_lbl = tk.Label(parent, bg=PANEL, text="", fg=MUTED,
                                    font=FONT_STATUS)
        self.src_img_lbl.pack(pady=(6, 0))

        # ── Target section ─────────────────────────────────────────────────────
        tk.Frame(parent, bg=BORDER, height=1).pack(fill='x', padx=16,
                                                    pady=(14, 0))
        tk.Label(parent, text="TARGET MIC", font=FONT_LABEL,
                 fg=ACCENT2, bg=PANEL).pack(anchor='w', padx=16, pady=(10, 4))

        self.tgt_var = tk.StringVar()
        self.tgt_filter_var = tk.StringVar()
        tgt_filter = tk.Entry(parent, textvariable=self.tgt_filter_var, font=FONT_STATUS,
                      bg=BG, fg=TEXT, insertbackground=TEXT, relief='flat')
        tgt_filter.pack(fill='x', padx=16, pady=(0, 4))
        self.tgt_filter_var.trace_add('write', lambda *_: self._apply_filters())

        self.tgt_listbox, tgt_frame = self._make_listbox(parent)
        tgt_frame.pack(fill='x', padx=16)
        self.tgt_listbox.bind('<<ListboxSelect>>', self._on_tgt_select)

        self.tgt_img_lbl = tk.Label(parent, bg=PANEL, text="", fg=MUTED,
                                    font=FONT_STATUS)
        self.tgt_img_lbl.pack(pady=(6, 0))

        # ── Buttons ────────────────────────────────────────────────────────────
        tk.Frame(parent, bg=BORDER, height=1).pack(fill='x', padx=16,
                                                    pady=(14, 0))

        btn_frame = tk.Frame(parent, bg=PANEL)
        btn_frame.pack(fill='x', padx=16, pady=12)

        self.plot_btn = tk.Button(btn_frame, text="▶  PLOT CURVES",
                                  font=FONT_BTN, fg=BG, bg=ACCENT,
                                  activebackground=ACCENT, relief='flat',
                                  bd=0, padx=12, pady=8,
                                  command=self._plot_curves, cursor='hand2')
        self.plot_btn.pack(fill='x', pady=(0, 6))

        self.match_btn = tk.Button(btn_frame, text="⚙  RUN MATCH",
                                   font=FONT_BTN, fg=BG, bg=ACCENT2,
                                   activebackground=ACCENT2, relief='flat',
                                   bd=0, padx=12, pady=8,
                                   command=self._run_match, cursor='hand2')
        self.match_btn.pack(fill='x')

        # Refresh
        tk.Button(parent, text="↻ refresh files", font=FONT_STATUS,
                  fg=MUTED, bg=PANEL, activeforeground=ACCENT,
                  activebackground=PANEL, relief='flat', bd=0,
                  command=self._refresh_files, cursor='hand2').pack(
                      anchor='w', padx=16, pady=(8, 0))

    def _make_listbox(self, parent):
        """Scrollable listbox with full-width names."""
        frame = tk.Frame(parent, bg=BORDER, bd=1, relief='flat')
        sb = tk.Scrollbar(frame, orient='vertical', bg=PANEL,
                          troughcolor=BG, bd=0, relief='flat',
                          highlightthickness=0)
        lb = tk.Listbox(frame, font=FONT_COMBO, bg=BG, fg=TEXT,
                        selectbackground=ACCENT, selectforeground=BG,
                        activestyle='none', relief='flat', bd=0,
                        highlightthickness=0, height=8,
                        yscrollcommand=sb.set,
                        exportselection=False)
        sb.config(command=lb.yview)
        sb.pack(side='right', fill='y')
        lb.pack(side='left', fill='both', expand=True)
        return lb, frame

    def _build_plot(self, parent):
        fig_bg = "#0a1018"
        self.fig, self.ax = plt.subplots(figsize=(7, 4.2), facecolor=fig_bg)
        self.ax.set_facecolor(fig_bg)
        self._style_axes()

        plot_frame = tk.Frame(parent, bg=BG)
        plot_frame.pack(fill='both', expand=True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=2, pady=2)

        # Small image panel at top right
        img_panel = tk.Frame(plot_frame, bg=BG)
        img_panel.place(relx=1.0, rely=0.0, anchor='ne', x=-10, y=10)

        self.src_plot_img = tk.Label(img_panel, bg=BG, text="source\nimage", fg=MUTED, font=FONT_STATUS)
        self.src_plot_img.pack(side='top', pady=(0, 4))
        self.tgt_plot_img = tk.Label(img_panel, bg=BG, text="target\nimage", fg=MUTED, font=FONT_STATUS)
        self.tgt_plot_img.pack(side='top', pady=(0, 0))

    def _style_axes(self):
        ax = self.ax
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.set_xlabel("Frequency (Hz)", color=MUTED, fontsize=8)
        ax.set_ylabel("Level (dB)", color=MUTED, fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, linestyle='--')
        ax.set_xscale('log')
        ax.set_xlim(20, 20000)
        ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        ax.set_xticklabels(['20', '50', '100', '200', '500', '1k', '2k',
                             '5k', '10k', '20k'], fontsize=7)
        ax.set_title("Frequency Response", color=TEXT, fontsize=9,
                     fontfamily='Courier New', pad=8)

    # ── Data helpers ───────────────────────────────────────────────────────────

    def _refresh_files(self):
        try:
            mics = get_mic_list()
        except Exception as e:
            messagebox.showerror("Error", f"Could not load mic list: {e}")
            return
        self._all_mics = sorted(mics, key=lambda m: (str(m[0]).lower(), str(m[1]).lower(), str(m[2]).lower()))
        self._apply_filters()
        self._set_status(f"{len(self._all_mics)} microphones found")

    def _list_label(self, mic_tuple):
        brand, model, s3id = mic_tuple
        short_id = s3id[-6:] if isinstance(s3id, str) and len(s3id) >= 6 else s3id
        return f"{brand} {model}  [{short_id}]"

    def _filter_mics(self, query):
        q = (query or '').strip().lower()
        if not q:
            return list(self._all_mics)
        return [m for m in self._all_mics if q in display_name(m).lower() or q in str(m[2]).lower()]

    def _apply_filters(self):
        self._src_items = self._filter_mics(self.src_filter_var.get())
        self._tgt_items = self._filter_mics(self.tgt_filter_var.get())

        self.src_listbox.delete(0, 'end')
        for m in self._src_items:
            self.src_listbox.insert('end', self._list_label(m))

        self.tgt_listbox.delete(0, 'end')
        for m in self._tgt_items:
            self.tgt_listbox.insert('end', self._list_label(m))

    def _selected_file(self, lb):
        """Return the mic tuple for the currently selected listbox item."""
        sel = lb.curselection()
        if not sel:
            return None
        idx = sel[0]
        items = self._src_items if lb is self.src_listbox else self._tgt_items
        if idx < 0 or idx >= len(items):
            return None
        return items[idx]

    def _on_src_select(self, event):
        f = self._selected_file(self.src_listbox)
        if f:
            self.src_var.set(display_name(f))
            self._load_side_panel_image(f, 'src')

    def _on_tgt_select(self, event):
        f = self._selected_file(self.tgt_listbox)
        if f:
            self.tgt_var.set(display_name(f))
            self._load_side_panel_image(f, 'tgt')

    def _request_image(self, mic_tuple, slot, widget, loading_text='loading...', empty_text='no image'):
        if not mic_tuple:
            widget.config(image='', text=empty_text)
            self._slot_images[slot] = None
            return

        s3id = mic_tuple[2]
        if s3id in self._image_cache:
            photo = self._image_cache[s3id]
            widget.config(image=photo, text='')
            self._slot_images[slot] = photo
            return

        self._pending_image_token[slot] = s3id
        widget.config(image='', text=loading_text)

        def worker():
            pil_img = fetch_mic_image_data(mic_tuple)
            self.after(0, lambda: self._apply_loaded_image(slot, widget, s3id, pil_img, empty_text))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_loaded_image(self, slot, widget, s3id, pil_img, empty_text):
        if self._pending_image_token.get(slot) != s3id:
            return
        if pil_img is None:
            widget.config(image='', text=empty_text)
            self._slot_images[slot] = None
            return
        photo = ImageTk.PhotoImage(pil_img)
        self._image_cache[s3id] = photo
        self._slot_images[slot] = photo
        widget.config(image=photo, text='')

    def _load_side_panel_image(self, csv_name, which):
        self._set_status(f"fetching image for {display_name(csv_name)}…")
        if which == 'src':
            self._request_image(csv_name, 'side_src', self.src_img_lbl)
        else:
            self._request_image(csv_name, 'side_tgt', self.tgt_img_lbl)
        self._set_status("ready")

    # ── Plot ───────────────────────────────────────────────────────────────────

    def _plot_curves(self):
        if self._is_busy:
            return

        src = self._selected_file(self.src_listbox)
        tgt = self._selected_file(self.tgt_listbox)
        if not src and not tgt:
            messagebox.showerror("Error", "Select at least one microphone.")
            return

        self._set_busy(True, "plotting curves...")

        self.ax.clear()
        self._style_axes()

        # Update plot strip images
        self._request_image(src, 'plot_src', self.src_plot_img)
        self._request_image(tgt, 'plot_tgt', self.tgt_plot_img)

        plotted = False
        if src:
            f, d = load_curve(src)
            if len(f):
                self.ax.plot(f, d, color=ACCENT, linewidth=1.6,
                             label=display_name(src), alpha=0.95)
                plotted = True

        if tgt:
            f, d = load_curve(tgt)
            if len(f):
                self.ax.plot(f, d, color=ACCENT2, linewidth=1.6,
                             label=display_name(tgt), alpha=0.95,
                             linestyle='--')
                plotted = True

        if plotted:
            self.ax.legend(fontsize=7, facecolor=PANEL,
                           edgecolor=BORDER, labelcolor=TEXT,
                           framealpha=0.9)
        self.canvas.draw()
        self._set_busy(False, "curves plotted")

    # ── Match ──────────────────────────────────────────────────────────────────

    def _run_match(self):
        if self._is_busy:
            return

        src_tuple = self._selected_file(self.src_listbox)
        tgt_tuple = self._selected_file(self.tgt_listbox)
        if not src_tuple or not tgt_tuple:
            messagebox.showerror("Error", "Select both source and target mics.")
            return

        self._set_busy(True, "running match...")

        def worker():
            try:
                efx_path, chn_path = run_matcher(src_tuple, tgt_tuple, show_plot=False)
                self.after(0, lambda: self._on_match_complete(src_tuple, tgt_tuple, efx_path, chn_path, None))
            except Exception as err:
                self.after(0, lambda: self._on_match_complete(src_tuple, tgt_tuple, None, None, err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_match_complete(self, src_tuple, tgt_tuple, efx_path, chn_path, err):
        if err is not None:
            self._set_busy(False, "ready")
            messagebox.showerror("Error", str(err))
            return

        src_disp = display_name(src_tuple)
        tgt_disp = display_name(tgt_tuple)
        self._set_busy(False, "match complete")
        messagebox.showinfo(
            "Done",
            f"Match complete:\n{src_disp}  ->  {tgt_disp}\n\nWritten:\n{efx_path}\n{chn_path}"
        )

    def _set_busy(self, busy, status):
        self._is_busy = busy
        state = 'disabled' if busy else 'normal'
        self.plot_btn.config(state=state)
        self.match_btn.config(state=state)
        self._set_status(status)

    def _set_status(self, msg):
        self.status_lbl.config(text=msg)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app = MicMatcherGUI()
    app.geometry('1020x620')
    app.mainloop()