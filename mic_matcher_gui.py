
import os
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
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
        df = pd.read_csv(MASTER_CSV)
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


MASTER_CSV = 'Master_Microphone_Frequency_Data.csv'

def get_mic_list():
    df = pd.read_csv(MASTER_CSV)
    # Drop duplicates for unique mics
    mics = df[['brand', 'model', 'S3 ID']].drop_duplicates()
    # Return as list of tuples
    return [ (row['brand'], row['model'], row['S3 ID']) for _, row in mics.iterrows() ]

def display_name(mic_tuple):
    brand, model, s3id = mic_tuple
    return f"{brand} {model}"

def load_curve(mic_tuple):
    brand, model, s3id = mic_tuple
    df = pd.read_csv(MASTER_CSV)
    mic_df = df[(df['brand'] == brand) & (df['model'] == model) & (df['S3 ID'] == s3id)]
    freqs = mic_df['frequency_hz'].values
    dbs = mic_df['db'].values
    return np.array(freqs), np.array(dbs)

def fetch_mic_image(mic_tuple):
    """Fetch mic photo from ATK S3 using S3 ID."""
    brand, model, s3id = mic_tuple
    if not s3id or not isinstance(s3id, str):
        return None
    url = f"https://atk-files-production.s3.amazonaws.com/gear/{s3id}/photo"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
        img = Image.open(BytesIO(data)).convert('RGBA')
        img.thumbnail((60, 100), Image.LANCZOS)
        return ImageTk.PhotoImage(img)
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
        mics = get_mic_list()
        display_map = {display_name(m).strip().lower(): m for m in mics}
        self._display_map = display_map
        for lb in (self.src_listbox, self.tgt_listbox):
            lb.delete(0, 'end')
            for m in mics:
                lb.insert('end', display_name(m).strip())
        self._set_status(f"{len(mics)} microphones found")

    def _selected_file(self, lb):
        """Return the mic tuple for the currently selected listbox item."""
        sel = lb.curselection()
        if not sel:
            return None
        label = lb.get(sel[0]).strip().lower()
        return self._display_map.get(label)

    def _on_src_select(self, event):
        f = self._selected_file(self.src_listbox)
        if f:
            self.src_var.set(f)
            self._load_side_panel_image(f, 'src')

    def _on_tgt_select(self, event):
        f = self._selected_file(self.tgt_listbox)
        if f:
            self.tgt_var.set(f)
            self._load_side_panel_image(f, 'tgt')

    def _load_side_panel_image(self, csv_name, which):
        self._set_status(f"fetching image for {display_name(csv_name)}…")
        self.update_idletasks()
        img = fetch_mic_image(csv_name)
        if which == 'src':
            self._src_img = img
            lbl_side = self.src_img_lbl
        else:
            self._tgt_img = img
            lbl_side = self.tgt_img_lbl

        if img:
            lbl_side.config(image=img, text="")
        else:
            lbl_side.config(image='', text="no image")
        self._set_status("ready")

    # ── Plot ───────────────────────────────────────────────────────────────────

    def _plot_curves(self):
        src = self._selected_file(self.src_listbox)
        tgt = self._selected_file(self.tgt_listbox)
        if not src and not tgt:
            messagebox.showerror("Error", "Select at least one microphone.")
            return

        self.ax.clear()
        self._style_axes()

        # Update plot strip images
        src_img = fetch_mic_image(src) if src else None
        tgt_img = fetch_mic_image(tgt) if tgt else None
        if src_img:
            self.src_plot_img.config(image=src_img, text="")
            self.src_plot_img.image = src_img
        else:
            self.src_plot_img.config(image='', text="no image")
        if tgt_img:
            self.tgt_plot_img.config(image=tgt_img, text="")
            self.tgt_plot_img.image = tgt_img
        else:
            self.tgt_plot_img.config(image='', text="no image")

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
            leg = self.ax.legend(fontsize=7, facecolor=PANEL,
                                  edgecolor=BORDER, labelcolor=TEXT,
                                  framealpha=0.9)
        self.canvas.draw()
        self._set_status("curves plotted")

    # ── Match ──────────────────────────────────────────────────────────────────

    def _run_match(self):
        src_label = self.src_listbox.get(self.src_listbox.curselection()) if self.src_listbox.curselection() else None
        tgt_label = self.tgt_listbox.get(self.tgt_listbox.curselection()) if self.tgt_listbox.curselection() else None
        if not src_label or not tgt_label:
            messagebox.showerror("Error", "Select both source and target mics.")
            return
        src_tuple = self._display_map.get(src_label.strip().lower())
        tgt_tuple = self._display_map.get(tgt_label.strip().lower())
        if not src_tuple or not tgt_tuple:
            messagebox.showerror("Error", "Could not find selected mic data.")
            return
        try:
            run_matcher(src_tuple, tgt_tuple, show_plot=True)
            src_disp = display_name(src_tuple)
            tgt_disp = display_name(tgt_tuple)
            messagebox.showinfo("Done", f"Match complete:\n{src_disp}  →  {tgt_disp}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _set_status(self, msg):
        self.status_lbl.config(text=msg)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app = MicMatcherGUI()
    app.geometry('1020x620')
    app.mainloop()