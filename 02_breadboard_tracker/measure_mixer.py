"""Mixer and LM386 measurements of mixer_test.asc or breadboard_tracker.asc.

usage: python measure_mixer.py [run.raw] [png] [t0 t1]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from raw_tools import read_raw, window, default_png

raw = sys.argv[1] if len(sys.argv) > 1 else 'mixer_test.raw'
png = sys.argv[2] if len(sys.argv) > 2 else default_png('mixer.png')
d = read_raw(raw)
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.05, d['t'][-1])


def uniform(*keys):
    """Resample on an even 10 us grid (the raw samples are not evenly spaced)."""
    t, *xs = window(d, t0, t1, *keys)
    tu = np.arange(t[0], t[-1], 10e-6)
    return [tu] + [np.interp(tu, t, x) for x in xs]


t, vm, mx, ln, sp, ao, wp = uniform('V(vmid)', 'V(mix)', 'V(line)', 'V(spk)', 'V(aout)', 'V(wip)')
print(f'mix {mx.min():.3f} .. {mx.max():.3f} V (MCP6002 rails ~0.05..4.95), peak around VMID {np.abs(mx - vm).max():.3f} V')
print(f'line peak {np.abs(ln).max():.3f} V (.wave full scale 1 V), rms {np.sqrt(np.mean(ln ** 2)):.3f} V')
print(f'LM386 input (wiper) peak {np.abs(wp).max() * 1e3:.1f} mV,  output aout {ao.min():.3f} .. {ao.max():.3f} V, '
      f'mean {ao.mean():.3f} V')
P = np.mean(sp ** 2) / 8
print(f'speaker peak {np.abs(sp).max():.3f} V, mean power {P * 1e3:.1f} mW, peak instantaneous {sp.max() ** 2 / 8 * 1e3:.0f} mW')
for k in ['V(out_l)', 'V(out_b)', 'V(kick_out)', 'V(hat_out)']:
    if k.lower() in {q.lower() for q in d}:
        tt, x = uniform(k)
        print(f'  {k:12s} peak from VMID {np.abs(x - vm).max():.3f} V')
tt, i5, v5, va, vp = uniform('I(V5)', 'V(v5)', 'V(vana)', 'V(vamp)')
i5 = -i5
print(f'supply current mean {i5.mean() * 1e3:.1f} mA, peak {i5.max() * 1e3:.0f} mA')
print(f'ripple p-p  v5 {1e3 * np.ptp(v5):.1f} mV, vana {1e3 * np.ptp(va):.1f} mV, vamp {1e3 * np.ptp(vp):.1f} mV, '
      f'vmid {1e3 * np.ptp(vm):.2f} mV')
fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
ax[0].plot(t, mx, lw=.4)
ax[0].axhline(vm.mean(), c='gray', lw=.5)
ax[0].set_ylabel('mix [V]')
ax[1].plot(t, sp, lw=.4, c='C1')
ax[1].set_ylabel('speaker [V]')
ax[2].plot(tt, i5 * 1e3, lw=.4, c='C3')
ax[2].set_ylabel('I(V5) [mA]')
ax[3].plot(tt, (v5 - v5.mean()) * 1e3, lw=.4, label='v5')
ax[3].plot(t, (vm - vm.mean()) * 1e3, lw=.6, label='vmid')
ax[3].set_ylabel('ripple [mV]')
ax[3].legend(loc='upper right')
ax[3].set_xlabel('t [s]')
for a in ax:
    a.grid(alpha=.3)
fig.suptitle('Mixer + LM386 (VOL wiper, 8 ohm)')
fig.tight_layout()
fig.savefig(png, dpi=110)
