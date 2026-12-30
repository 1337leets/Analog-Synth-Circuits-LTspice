"""Pitch, envelope and output level of lead_bass.asc.

usage: python measure_lead_bass.py [lead_bass.raw] [png]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from raw_tools import read_raw, window, time_avg, default_png
import song

raw = sys.argv[1] if len(sys.argv) > 1 else 'lead_bass.raw'
png = sys.argv[2] if len(sys.argv) > 2 else default_png('lead_bass.png')
d = read_raw(raw)
CHANNELS = dict(_l=(song.LEAD, 1.03e-3, 'LEAD', 'lead_block.wav'), _b=(song.BASS, 1.37e-3, 'BASS', 'bass_block.wav'))
fig, ax = plt.subplots(3, 2, figsize=(14, 11))
ax = ax.ravel()
for k, (s, (pattern, delay, name, wav)) in enumerate(CHANNELS.items()):
    print(f'===== {name} =====')
    errors = []
    for a, b, n in song.notes(pattern, delay):
        tt, x = window(d, a + 0.01, b, f'V(saw{s})')
        up = np.where((x[:-1] < 2.1) & (x[1:] >= 2.1))[0]
        if len(up) < 3:
            continue
        tu = tt[up] + (2.1 - x[up]) * (tt[up + 1] - tt[up]) / (x[up + 1] - x[up])
        f = (len(tu) - 1) / (tu[-1] - tu[0])
        target = 261.63 * 2 ** song.octave(n)
        errors.append((n, f, target, 1200 * np.log2(f / target)))
    h = np.array([e[3] for e in errors])
    print(f'{len(h)} notes measured, mean error {h.mean():+.1f} cent, worst {h[np.argmax(abs(h))]:+.1f} cent')
    for n in sorted(set(e[0] for e in errors), key=song.octave):
        e = [x for x in errors if x[0] == n][0]
        print(f'  {n:4s} {e[1]:8.2f} Hz (target {e[2]:8.2f})  {e[3]:+5.1f} cent')
    # attack on the first note (the envelope starts from 0), release at the end of the longest note
    a, b, n = song.notes(pattern, delay)[0]
    tt, z = window(d, 0, b, f'V(env{s})')
    zp = z.max()
    t63 = tt[np.argmax(z > 0.632 * zp)]
    a2, b2, n2 = max(song.notes(pattern, delay), key=lambda q: q[1] - q[0])
    tt, z = window(d, b2, b2 + 0.4, f'V(env{s})')
    m = (tt > b2 + 2e-3) & (z > 1.0)
    fit = np.polyfit(tt[m], np.log(z[m] - 0.5), 1)
    print(f'envelope peak {zp:.2f} V, attack tau (0 to 63 %, first note) {1e3 * (t63 - a):.1f} ms, '
          f'release tau (end of {n2}) {-1e3 / fit[0]:.0f} ms')
    tt, ln = window(d, 0.05, 9.0, f'V(line{s})')
    print(f'line peak {abs(ln).max():.3f} V')
    tt, sw, ou = window(d, 0.5, 0.52 if s == '_l' else 0.56, f'V(saw{s})', f'V(out{s})')
    ax[k].plot((tt - tt[0]) * 1e3, sw, label=f'V(saw{s}) sawtooth')
    ax[k].plot((tt - tt[0]) * 1e3, ou, label=f'V(out{s}) VCA + filter')
    ax[k].set_title(f'{name}, sawtooth and filtered output')
    ax[k].set_xlabel('ms')
    ax[k].legend()
    tt, g, z = window(d, 0, 2.2, f'V(gate{s})', f'V(env{s})')
    ax[2 + k].plot(tt, g, lw=0.6, label='gate (MCU)')
    ax[2 + k].plot(tt, z, label='envelope')
    ax[2 + k].legend()
    ax[2 + k].set_xlabel('s')
    ax[2 + k].set_title(f'{name}, gate and envelope (first 2 bars)')
    tt, ln = window(d, 0, 9.03, f'V(line{s})')
    ax[4 + k].plot(tt, ln, lw=0.3)
    ax[4 + k].set_title(f'{name}, line output ({wav})')
    ax[4 + k].set_xlabel('s')
tt, i5 = window(d, 0.05, 9.0, 'I(V5)')
print(f'5 V current mean {-time_avg(tt, i5) * 1e3:.2f} mA, peak {-i5.min() * 1e3:.1f} mA')
tt, ln = window(d, 0, 0.05, 'V(line_l)')
print(f'start-up (first 50 ms) line_l range {ln.min():.3f}..{ln.max():.3f} V')
fig.tight_layout()
fig.savefig(png, dpi=100)
