"""Measurements and plots of kick.asc.

usage: python measure_kick.py [kick.raw] [png] [behavioral_kick.wav]
"""
import sys
import wave
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from raw_tools import read_raw, window, bands, time_avg, default_png

raw = sys.argv[1] if len(sys.argv) > 1 else 'kick.raw'
png = sys.argv[2] if len(sys.argv) > 2 else default_png('kick.png')
d = read_raw(raw)
HITS = [1.71e-3 + k * 4 * 60 / 110 / 4 for k in range(8)]
t, x, vm = window(d, HITS[1], HITS[2] - 1e-3, 'V(kick_out)', 'V(vmid)')
y = x - vm
# frequency from the zero crossings, starting 7 ms after the hit
m = t > HITS[1] + 7e-3
tt, yy = t[m], y[m]
z = np.where((yy[:-1] < 0) & (yy[1:] >= 0))[0]
zt = tt[z] - yy[z] * (tt[z + 1] - tt[z]) / (yy[z + 1] - yy[z])
f = (len(zt[:8]) - 1) / (zt[7] - zt[0])
# decay from the peak of every period
pk = np.array([[tt[a:b][np.argmax(yy[a:b])], yy[a:b].max()] for a, b in zip(z[:-1], z[1:])])
g = pk[:, 1] > 0.02 * pk[0, 1]
fit = np.polyfit(pk[g, 0], np.log(pk[g, 1]), 1)
tau = -1 / fit[0]
print(f'kick frequency {f:.2f} Hz (target 55),  decay tau {tau * 1e3:.1f} ms (target 80)')
print(f'kick_out peak (from VMID) {np.abs(y).max():.3f} V,  range {x.min():.3f} .. {x.max():.3f} V')
t, ln = window(d, 0.0, 2.2, 'V(line)')
print(f'line peak {np.abs(ln).max():.3f} V')
t, im = window(d, 0.0, 2.2, 'I(Rmcu)')
print(f'MCU pin current peak {np.abs(im).max() * 1e3:.3f} mA')
t, i5, v5, va = window(d, 0.1, 2.2, 'I(V5)', 'V(v5)', 'V(vana)')
i5 = -i5
print(f'supply current mean {time_avg(t, i5) * 1e3:.3f} mA, peak {i5.max() * 1e3:.2f} mA,  '
      f'vana p-p {1e3 * (va.max() - va.min()):.2f} mV')

fig, ax = plt.subplots(2, 2, figsize=(14, 8))
ax = ax.ravel()
t, pc, kx, ko, vm = window(d, HITS[1] - 5e-3, HITS[1] + 0.35, 'V(pc2)', 'V(kx)', 'V(kick_out)', 'V(vmid)')
ax[0].plot((t - HITS[1]) * 1e3, pc, label='V(pc2) MCU pin')
ax[0].plot((t - HITS[1]) * 1e3, ko, label='V(kick_out)')
ax[0].plot((t - HITS[1]) * 1e3, vm + np.abs(ko - vm).max() * np.exp(-(t - HITS[1]) / tau), 'k--', lw=0.8,
           label=f'envelope, tau = {tau * 1e3:.0f} ms')
ax[0].set_title(f'1) One hit, a decaying {f:.1f} Hz sine')
ax[0].set_xlabel('ms')
ax[0].legend()
ax[1].plot((t - HITS[1]) * 1e3, kx - vm, label='V(kx) - VMID (middle of the bridged-T)')
ax[1].set_xlim(-5, 60)
ax[1].set_title('2) Middle node in the first moments of the hit')
ax[1].set_xlabel('ms')
ax[1].legend()
t, ln = window(d, 0, 2.2, 'V(line)')
ax[2].plot(t, ln, lw=0.5)
ax[2].set_title('3) Line output (kick_block.wav)')
ax[2].set_xlabel('s')
t, i5 = window(d, HITS[1] - 5e-3, HITS[1] + 0.1, 'I(V5)')
ax[3].plot((t - HITS[1]) * 1e3, -i5 * 1e3)
ax[3].set_title('4) 5 V supply current')
ax[3].set_xlabel('ms')
ax[3].set_ylabel('mA')
fig.tight_layout()
fig.savefig(png, dpi=105)
if len(sys.argv) > 3:
    t, ln = window(d, HITS[1], HITS[1] + 0.5, 'V(line)')
    tu = np.arange(t[0], t[-1], 1 / 44100)
    xg = np.interp(tu, t, ln)
    w = wave.open(sys.argv[3])
    yb = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768
    print('band energy %     <2k  2-6k  6-22k')
    print('real parts      ', ' '.join(f'{v:5.1f}' for v in bands(xg, 44100)))
    print('behavioral      ', ' '.join(f'{v:5.1f}' for v in bands(yb, 44100)))
