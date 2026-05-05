from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PREAMP_GAIN = "+0.0"
PREAMP_PHANTOM = "OFF"
PREAMP_OTHER = "0"


def detect_shelves(freqs, diff_raw):
    low = [d for f, d in zip(freqs, diff_raw) if f < 120]
    mid = [d for f, d in zip(freqs, diff_raw) if 300 < f < 1000]
    high = [d for f, d in zip(freqs, diff_raw) if f > 8000]
    mid2 = [d for f, d in zip(freqs, diff_raw) if 1000 < f < 4000]
    low_avg = sum(low) / len(low) if low else 0
    mid_avg = sum(mid) / len(mid) if mid else 0
    high_avg = sum(high) / len(high) if high else 0
    mid2_avg = sum(mid2) / len(mid2) if mid2 else 0
    use_low_shelf = abs(low_avg - mid_avg) > 3
    use_high_shelf = abs(high_avg - mid2_avg) > 3
    return use_low_shelf, use_high_shelf, low_avg - mid_avg, high_avg - mid2_avg


def interpolate_log(x_target, x_data, y_data):
    log_x = [math.log10(x) for x in x_data]
    log_target = math.log10(x_target)
    if log_target <= log_x[0]:
        return y_data[0]
    if log_target >= log_x[-1]:
        return y_data[-1]
    for i in range(len(log_x) - 1):
        if log_x[i] <= log_target <= log_x[i + 1]:
            t = (log_target - log_x[i]) / (log_x[i + 1] - log_x[i])
            return y_data[i] + t * (y_data[i + 1] - y_data[i])
    return 0


def smooth_log(freqs, dbs, width=0.05):
    out = []
    for f in freqs:
        acc, wsum = 0.0, 0.0
        for f2, d2 in zip(freqs, dbs):
            dist = abs(math.log10(f) - math.log10(f2))
            w = math.exp(-(dist**2) / (2 * width**2))
            acc += d2 * w
            wsum += w
        out.append(acc / wsum if wsum else 0)
    return out


def bell_response(f, f0, gain, Q):
    return gain / (1 + ((math.log10(f / f0) * Q * 2) ** 2))


def error_weight(f):
    if f < 80:
        return 0.3
    if f < 150:
        return 0.5
    if f < 200:
        return 0.7
    if f > 10000:
        return 0.6
    return 1.0


def fit_peq(freqs, diff, bands=4, min_octave_dist=0.5):
    residual = list(diff)
    filters = []
    used_freqs = []
    for _ in range(bands):
        valid_idxs = []
        for i, f in enumerate(freqs):
            if 60 <= f <= 12000 and all(abs(math.log2(f / fc)) >= min_octave_dist for fc in used_freqs):
                valid_idxs.append(i)
        if not valid_idxs:
            break
        idx = max(valid_idxs, key=lambda i: abs(residual[i]))
        f0 = freqs[idx]
        err = residual[idx]
        best = None
        best_error = float("inf")
        for Q in [0.5, 1, 2, 4, 6]:
            gain = max(-9, min(9, err))
            new_res = []
            total_error = 0.0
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
        return f"{round(f / 1000, 2)}k".replace(".0k", "k")
    return f"{int(f)}"


def get_master_df(master_csv: str | Path):
    return pd.read_csv(master_csv)


def get_mic_list(master_csv: str | Path):
    df = get_master_df(master_csv)
    mics = df[["brand", "model", "S3 ID"]].drop_duplicates()
    return [(row["brand"], row["model"], row["S3 ID"]) for _, row in mics.iterrows()]


def display_name(mic_tuple):
    return f"{mic_tuple[0]} {mic_tuple[1]}"


def resolve_mic(query: str, mic_list: Iterable[tuple[str, str, str]]):
    q = query.strip().lower()
    by_id = [m for m in mic_list if str(m[2]).lower() == q]
    if len(by_id) == 1:
        return by_id[0]

    by_exact_name = [m for m in mic_list if display_name(m).lower() == q]
    if len(by_exact_name) == 1:
        return by_exact_name[0]

    by_contains = [m for m in mic_list if q in display_name(m).lower()]
    if len(by_contains) == 1:
        return by_contains[0]

    if len(by_id) > 1 or len(by_exact_name) > 1 or len(by_contains) > 1:
        raise ValueError(f"Ambiguous mic query: '{query}'. Please use full S3 ID.")

    raise ValueError(f"Mic not found: '{query}'.")


def run_matcher(src_tuple, tgt_tuple, master_csv: str | Path, out_dir: str | Path = ".", show_plot: bool = False):
    df = get_master_df(master_csv)

    def get_curve(mic_tuple):
        brand, model, s3id = mic_tuple
        mic_df = df[(df["brand"] == brand) & (df["model"] == model) & (df["S3 ID"] == s3id)]
        freqs = mic_df["frequency_hz"].values
        dbs = mic_df["db"].values
        if len(freqs) == 0:
            raise ValueError(f"No curve data found for {brand} {model} ({s3id}).")
        return np.array(freqs), np.array(dbs)

    sf, sd = get_curve(src_tuple)
    tf, td = get_curve(tgt_tuple)

    freqs = [20 * (1.1**i) for i in range(75)]
    diff_raw = [interpolate_log(f, tf, td) - interpolate_log(f, sf, sd) for f in freqs]

    geq_freqs = [
        20,
        25,
        31.5,
        40,
        50,
        63,
        80,
        100,
        125,
        160,
        200,
        250,
        315,
        400,
        500,
        630,
        800,
        1000,
        1250,
        1600,
        2000,
        2500,
        3150,
        4000,
        5000,
        6300,
        8000,
        10000,
        12500,
        16000,
        20000,
    ]
    geq = [round(interpolate_log(f, freqs, diff_raw) * 2) / 2 for f in geq_freqs]
    geq_smooth = []
    for i in range(len(geq)):
        n = geq[max(0, i - 1) : min(len(geq), i + 2)]
        geq_smooth.append(sum(n) / len(n))

    diff_smooth = smooth_log(freqs, diff_raw, width=0.05)
    use_low_shelf, use_high_shelf, low_gain, high_gain = detect_shelves(freqs, diff_raw)
    filters = []
    bands_left = 4
    low_band_used = False

    if use_low_shelf:
        shelf_gain = max(-3, min(3, low_gain))
        filters.append((120, shelf_gain, 0.7, "LShv"))
        bands_left -= 1
        low_band_used = True

    if use_high_shelf:
        bands_left -= 1

    peq_filters, _ = fit_peq(freqs, diff_smooth, bands=bands_left)
    for f0, g, Q in peq_filters:
        if f0 < 150 and low_band_used:
            continue
        if f0 < 150:
            g = max(-3, min(3, g))
            Q = min(Q, 1.0)
            low_band_used = True
        filters.append((f0, g, Q, "PEQ"))

    if use_high_shelf:
        filters.append((10000, max(-9, min(9, high_gain)), 0.7, "HShv"))

    def tuple_to_name(t):
        return f"{t[0]}_{t[1]}_{t[2]}".replace(" ", "_")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_name = f"{tuple_to_name(src_tuple)}_TO_{tuple_to_name(tgt_tuple)}"
    efx_path = out_path / f"{base_name}.efx"
    chn_path = out_path / f"{base_name}.chn"

    with efx_path.open("w", encoding="utf-8") as f:
        f.write("type GEQ2\n")
        f.write("par " + " ".join(str(x) for x in geq_smooth + [0.0] + geq_smooth + [0.0]))

    lines = ["#4.0#"]
    lines.append(f"/preamp {PREAMP_GAIN} {PREAMP_PHANTOM} OFF 80 {PREAMP_OTHER}")
    lines.append("/eq ON")
    lines.append("/ha hpf ON 80")
    for i, (f0, g, Q, mode) in enumerate(filters):
        lines.append(f"/eq/{i + 1} {mode} {format_freq(f0)} {round(g, 2)} {round(Q, 2)}")

    with chn_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    plot_path = None
    if show_plot:
        import matplotlib.pyplot as plt

        plot_path = out_path / f"{base_name}.png"
        plt.figure(figsize=(8, 4))
        plt.plot(freqs, diff_raw, label="Raw Diff")
        plt.plot(freqs, diff_smooth, label="Smoothed Diff")
        plt.title("Matching Curve (Target - Source)")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("dB")
        plt.xscale("log")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=140)
        plt.close()

    return {
        "efx_path": str(efx_path),
        "chn_path": str(chn_path),
        "plot_path": str(plot_path) if plot_path else None,
        "source": src_tuple,
        "target": tgt_tuple,
    }
