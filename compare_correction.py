import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# --- User input: .chn filename and master CSV ---
chn_file = r"C:\Users\AV Admin\ATK_FrequencyCurves\Shure_SM57_5cbe99d00cb5fc4ef8459c14_TO_Sterling_ST151_5c44a0606b9a6239a4f7e0a1.chn"
master_csv = "Master_Microphone_Frequency_Data.csv"

# --- 1. Parse S3 IDs from filename ---
match = re.search(r'_(\w{24})_TO_.*_(\w{24})', chn_file)
if not match:
    raise ValueError("Could not parse S3 IDs from filename")
src_id, tgt_id = match.group(1), match.group(2)

# --- 2. Load frequency response data ---
df = pd.read_csv(master_csv)
src = df[df['S3 ID'] == src_id].sort_values('frequency_hz')
tgt = df[df['S3 ID'] == tgt_id].sort_values('frequency_hz')

# --- 3. Interpolate to common frequency grid (log-spaced) ---
freqs = np.logspace(np.log10(max(src['frequency_hz'].min(), tgt['frequency_hz'].min())),
                    np.log10(min(src['frequency_hz'].max(), tgt['frequency_hz'].max())),
                    300)
src_db = np.interp(freqs, src['frequency_hz'], src['db'])
tgt_db = np.interp(freqs, tgt['frequency_hz'], tgt['db'])
diff = tgt_db - src_db

# --- 4. Parse .chn file for EQ bands ---
def parse_chn(filename):
    eqs = []
    hpf = None
    with open(filename) as f:
        for line in f:
            if '/ha hpf' in line:
                m = re.search(r'/ha hpf ON (\d+)', line)
                if m:
                    hpf = float(m.group(1))
            if '/eq/' in line:
                # Accept lines like: /eq/1 LShv 120 3 0.7
                m = re.match(r'/eq/\d+\s+(\w+)\s+([\d.]+k?)\s+([-\d.]+)\s+([\d.]+)', line.strip())
                if m:
                    mode = m.group(1)
                    freq_str = m.group(2)
                    if 'k' in freq_str:
                        freq = float(freq_str.replace('k','')) * 1000
                    else:
                        freq = float(freq_str)
                    gain = float(m.group(3))
                    Q = float(m.group(4))
                    eqs.append((mode, freq, gain, Q))
    return hpf, eqs

hpf, eqs = parse_chn(chn_file)

# --- 5. Simulate EQ curve ---
def bell(f, f0, g, Q):
    return g / (1 + ((np.log10(f/f0)*Q*2)**2))

def shelf(f, f0, g, Q, type_):
    # Simple shelf: step at f0, smooth with Q
    if type_ == 'LShv':
        return g * (1 / (1 + np.exp((np.log10(f)-np.log10(f0))*Q*4)))
    elif type_ == 'HShv':
        return g * (1 - 1 / (1 + np.exp((np.log10(f)-np.log10(f0))*Q*4)))
    return 0

def hpf_curve(f, cutoff):
    # 2nd order HPF, -3dB at cutoff, -12dB/octave
    return -12 * np.log2(np.maximum(f, cutoff)/cutoff) * (f < cutoff)

eq_curve = np.zeros_like(freqs)
if hpf:
    eq_curve += hpf_curve(freqs, hpf)
for mode, f0, g, Q in eqs:
    if mode == 'PEQ':
        eq_curve += bell(freqs, f0, g, Q)
    elif mode in ('LShv', 'HShv'):
        eq_curve += shelf(freqs, f0, g, Q, mode)

# --- 6. Plot ---
plt.figure(figsize=(10,5))
plt.semilogx(freqs, diff, label='Target - Source (raw diff)', color='k')
plt.semilogx(freqs, eq_curve, label='Correction curve (.chn)', color='r', linestyle='--')
plt.xlabel('Frequency (Hz)')
plt.ylabel('dB')
plt.title('Mic Matching Correction vs. Raw Difference')
plt.legend()
plt.grid(True, which='both', ls='--', alpha=0.5)
plt.tight_layout()
plt.show()