# ------------------ SHELF DETECTION ------------------
def detect_shelves(freqs, diff_raw):
    # Low shelf detection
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
import os
import csv
import re
import math
import matplotlib.pyplot as plt

DATA_DIR = 'microphone_curves'

PREAMP_GAIN = "+0.0"
PREAMP_PHANTOM = "OFF"
PREAMP_OTHER = "0"

# ------------------ CSV ------------------
def load_csv(filepath):
    freqs, dbs = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            freqs.append(float(row[0]))
            dbs.append(float(row[1]))
    return freqs, dbs

# ------------------ INTERPOLATION ------------------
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

# ------------------ LOG SMOOTH (FOR FIT ONLY) ------------------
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

# ------------------ BELL FILTER MODEL ------------------
def bell_response(f, f0, gain, Q):
    return gain / (1 + ((math.log10(f/f0)*Q*2)**2))

# ------------------ ERROR WEIGHT ------------------
def error_weight(f):
    if f < 80: return 0.6
    if f > 10000: return 0.6
    if f < 150: return 0.7
    return 1.0

# ------------------ ITERATIVE PEQ FIT ------------------
def fit_peq(freqs, diff, bands=4):
    residual = list(diff)
    filters = []

    for _ in range(bands):
        # Only consider PEQ centers between 60 Hz and 12 kHz
        valid_idxs = [i for i, f in enumerate(freqs) if 60 <= f <= 12000]
        if not valid_idxs:
            break
        idx = max(valid_idxs, key=lambda i: abs(residual[i]))
        f0 = freqs[idx]
        err = residual[idx]

        best = None
        best_error = float('inf')

        for Q in [0.5, 1, 2, 4, 6]:
            if f0 < 80:
                Q = min(Q, 1.0)

            gain = max(-9, min(9, err))  # Clamp gain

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

        if best is None:
            break
        f0, gain, Q, residual = best
        filters.append((f0, gain, Q))

    return filters, residual

# ------------------ FORMAT ------------------
def format_freq(f):
    if f >= 1000:
        return f"{round(f/1000,2)}k".replace(".0k","k")
    return f"{int(f)}"

# ------------------ MAIN ------------------
def main():
    mics = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]

    print("Select mics:")
    for i, m in enumerate(mics):
        print(i, m)

    src = mics[int(input("Source: "))]
    tgt = mics[int(input("Target: "))]

    sf, sd = load_csv(os.path.join(DATA_DIR, src))
    tf, td = load_csv(os.path.join(DATA_DIR, tgt))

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

    # light smoothing AFTER sampling
    geq_smooth = []
    for i in range(len(geq)):
        n = geq[max(0,i-1):min(len(geq),i+2)]
        geq_smooth.append(sum(n)/len(n))

    # ---------- PEQ ----------

    diff_smooth = smooth_log(freqs, diff_raw, width=0.05)

    # Shelf detection
    use_low_shelf, use_high_shelf, low_gain, high_gain = detect_shelves(freqs, diff_raw)

    filters = []
    shelf_params = {}
    bands_left = 4

    # Reserve band 1 for low shelf if needed
    if use_low_shelf:
        # Place shelf at 120 Hz, Q=0.7
        filters.append((120, max(-9, min(9, low_gain)), 0.7, 'LShv'))
        shelf_params['low'] = (120, max(-9, min(9, low_gain)), 0.7)
        bands_left -= 1

    # Reserve band 4 for high shelf if needed
    if use_high_shelf:
        # Place shelf at 10000 Hz, Q=0.7
        shelf_params['high'] = (10000, max(-9, min(9, high_gain)), 0.7)
        bands_left -= 1

    # Fit remaining bands as PEQ (bell)
    peq_filters, residual = fit_peq(freqs, diff_smooth, bands=bands_left)
    for f0, g, Q in peq_filters:
        filters.append((f0, g, Q, 'PEQ'))

    # If high shelf, add as last band
    if use_high_shelf:
        filters.append((10000, max(-9, min(9, high_gain)), 0.7, 'HShv'))

    # ---------- EXPORT ----------
    base = f"{src.replace('.csv','')}_TO_{tgt.replace('.csv','')}"

    # GEQ
    with open(base + ".efx", "w") as f:
        f.write("type GEQ2\n")
        f.write("par " + " ".join(str(x) for x in geq_smooth + [0.0] + geq_smooth + [0.0]))

    # PEQ
    lines = ["#4.0#"]
    lines.append(f"/preamp {PREAMP_GAIN} {PREAMP_PHANTOM} OFF 80 {PREAMP_OTHER}")
    lines.append("/eq ON")

    for i, (f0, g, Q, mode) in enumerate(filters):
        lines.append(f"/eq/{i+1} {mode} {format_freq(f0)} {round(g,2)} {round(Q,2)}")

    with open(base + ".chn", "w") as f:
        f.write("\n".join(lines))

    print("Files written.")

    # ---------- GRAPH ----------
    fitted = []
    for f in freqs:
        val = 0
        for f0, g, Q, mode in filters:
            if mode == 'PEQ':
                val += bell_response(f, f0, g, Q)
            elif mode == 'LShv':
                # Simple low shelf model: apply gain below shelf freq
                val += g if f < f0 else 0
            elif mode == 'HShv':
                # Simple high shelf model: apply gain above shelf freq
                val += g if f > f0 else 0
        fitted.append(val)

    plt.figure()
    plt.semilogx(freqs, diff_raw, label="Raw Diff")
    plt.semilogx(freqs, diff_smooth, label="Smoothed (fit)")
    plt.semilogx(freqs, fitted, label="EQ Fit (with shelves)")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()