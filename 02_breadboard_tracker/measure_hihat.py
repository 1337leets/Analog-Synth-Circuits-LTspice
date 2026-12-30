"""Measurements and plots of hihat.asc.

usage: python measure_hihat.py [hihat.raw] [png] [behavioral_hat.wav]
"""
import sys
import wave
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from raw_tools import read_raw, window, frequency, bands, time_avg, default_png

raw = sys.argv[1] if len(sys.argv) > 1 else 'hihat.raw'
png = sys.argv[2] if len(sys.argv) > 2 else default_png('hihat.png')
d = read_raw(raw)
TARGET = (205.3, 304.4, 369.6, 522.7, 540, 800)
print('--- oscillators (0.2 to 2.2 s) ---')
fs = []
for i, f0 in enumerate(TARGET):
    t, x = window(d, 0.2, 2.2, f'V(o{i})')
    f = frequency(t, x, 2.5)
    fs.append(f)
    print(f'o{i}: {f:7.2f} Hz  target {f0:6.1f}  {100 * (f / f0 - 1):+5.2f} %  {1200 * np.log2(f / f0):+5.1f} cent')
print(f'difference of the 522.7/540 pair: {fs[4] - fs[3]:.2f} Hz')
print('--- envelope ---')
t, z = window(d, 0.26, 0.40, 'V(env)')
zp = z.max()
tp = t[z.argmax()]
m = (t > tp + 2e-3) & (z > 1.0) & (z < 0.8 * zp)
fit = np.polyfit(t[m], np.log(z[m] - 0.32), 1)      # asymptote 0.62 V * 24k/(24k+22k)
print(f'envelope peak {zp:.3f} V,  decay tau {-1e3 / fit[0]:.1f} ms')
t, ab = window(d, 0.26, 0.40, 'V(abc)')
print(f'abc pin {ab.max():.3f} V -> Iabc peak ~{(zp - ab.max()) / 22e3 * 1e6:.0f} uA')
t, im = window(d, 0.26, 0.40, 'I(Rmcu)')
print(f'MCU pin current peak {abs(im).max() * 1e3:.2f} mA')
print('--- output ---')
t, ln = window(d, 0.0, 0.27, 'V(line)')
print(f'silence (0.2 to 0.27 s, no trigger): line peak {abs(ln[t > 0.2]).max() * 1e3:.2f} mV')
t, ln = window(d, 0.27, 2.2, 'V(line)')
print(f'line peak {abs(ln).max():.3f} V')
t, ho = window(d, 0.27, 2.2, 'V(hat_out)')
print(f'hat_out range {ho.min():.3f} .. {ho.max():.3f} V')
print('--- supply ---')
t, i5, v5, vhc, va = window(d, 0.3, 2.2, 'I(V5)', 'V(v5)', 'V(vhc)', 'V(vana)')
i5 = -i5
print(f'supply current mean {time_avg(t, i5) * 1e3:.2f} mA, peak {i5.max() * 1e3:.1f} mA')
print(f'v5 {v5.min():.4f}..{v5.max():.4f}  vhc p-p {1e3 * (vhc.max() - vhc.min()):.1f} mV  '
      f'vana p-p {1e3 * (va.max() - va.min()):.1f} mV')

fig, ax = plt.subplots(3, 2, figsize=(14, 11))
ax = ax.ravel()
for i in (0, 5):
    t, x = window(d, 0.5, 0.51, f'V(o{i})')
    ax[0].plot(t * 1e3, x, label=f'o{i} ({fs[i]:.1f} Hz)')
ax[0].set_title('1) 74HC14 outputs, 0 to 5 V squares (42 % duty, not symmetric)')
ax[0].legend()
ax[0].set_xlabel('ms')
t, hm, hp = window(d, 0.5, 0.51, 'V(hmix)', 'V(hhp)')
ax[1].plot(t * 1e3, hm, label='V(hmix)')
ax[1].plot(t * 1e3, hp, label='V(hhp), around VMID = 2.5 V')
ax[1].legend()
ax[1].set_xlabel('ms')
ax[1].set_title('2) Sum and high-pass')
t, pc, z, ab = window(d, 0.27, 0.40, 'V(pc3)', 'V(env)', 'V(abc)')
ax[2].plot(t * 1e3, pc, label='V(pc3) MCU pin')
ax[2].plot(t * 1e3, z, label='V(env)')
ax[2].plot(t * 1e3, ab, label='V(abc)')
ax[2].set_title(f'3) Trigger and envelope, peak {zp:.2f} V, tau {-1e3 / fit[0]:.0f} ms')
ax[2].legend()
ax[2].set_xlabel('ms')
t, ln = window(d, 0.0, 2.2, 'V(line)')
ax[3].plot(t, ln, lw=0.3)
ax[3].set_title('4) Line output (hihat_block.wav)')
ax[3].set_xlabel('s')
t, i5 = window(d, 0.5, 0.52, 'I(V5)')
ax[4].plot(t * 1e3, -i5 * 1e3, lw=0.5)
ax[4].set_title('5) 5 V supply current, a short spike whenever a gate switches')
ax[4].set_xlabel('ms')
ax[4].set_ylabel('mA')
t, vhc = window(d, 0.5, 0.52, 'V(vhc)')
ax[5].plot(t * 1e3, (vhc - time_avg(t, vhc)) * 1e3, lw=0.5)
ax[5].set_title('6) Ripple on the 74HC14 supply pin (deviation from the mean)')
ax[5].set_xlabel('ms')
ax[5].set_ylabel('mV')
fig.tight_layout()
fig.savefig(png, dpi=105)
if len(sys.argv) > 3:
    t, ln = window(d, 0.27, 2.2, 'V(line)')
    tu = np.arange(t[0], t[-1], 1 / 44100)
    x = np.interp(tu, t, ln)
    w = wave.open(sys.argv[3])
    y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768
    print('band energy %     <2k  2-6k  6-22k')
    print('real parts      ', ' '.join(f'{v:5.1f}' for v in bands(x, 44100)))
    print('behavioral      ', ' '.join(f'{v:5.1f}' for v in bands(y, 44100)))
