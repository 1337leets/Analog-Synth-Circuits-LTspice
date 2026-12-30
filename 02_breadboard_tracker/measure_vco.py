"""Pitch accuracy of vco_test.asc.

usage: python measure_vco.py [vco_test.raw] [png] [RREF RSC]
With RREF and RSC the script suggests trimmer values that remove the scale and offset errors.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from raw_tools import read_raw, window, time_avg, default_png

NOTES = [('C4', 0.0), ('E4', 4 / 12), ('G4', 7 / 12), ('A4', 9 / 12), ('B4', 11 / 12), ('C5', 1.0),
         ('D5', 14 / 12), ('E5', 16 / 12), ('G5', 19 / 12), ('A5', 21 / 12), ('C6', 2.0), ('C7', 3.0)]
STEP = 0.08                                   # 80 ms per note, as in vco_cv_test.txt
raw = sys.argv[1] if len(sys.argv) > 1 else 'vco_test.raw'
png = sys.argv[2] if len(sys.argv) > 2 else default_png('vco.png')
d = read_raw(raw)
F0 = 261.63
T0 = float(os.environ.get('T0', '0.03'))      # measure from this many seconds into each note
res = []
for i, (name, cv) in enumerate(NOTES):
    t, x, ic, em = window(d, i * STEP + T0, (i + 1) * STEP, 'V(saw_l)', 'Ic(Q2_l)', 'V(em_l)')
    up = np.where((x[:-1] < 2.1) & (x[1:] >= 2.1))[0]
    tu = t[up] + (2.1 - x[up]) * (t[up + 1] - t[up]) / (x[up + 1] - x[up])
    f = (len(tu) - 1) / (tu[-1] - tu[0])
    res.append((name, cv, f, x.min(), x.max(), time_avg(t, ic), time_avg(t, em)))
cv = np.array([r[1] for r in res])
f = np.array([r[2] for r in res])
octv = np.log2(f / F0)
error = 1200 * (octv - cv)
a, b = np.polyfit(cv[:-2], octv[:-2], 1)      # straight line over the range of the song (C4 to A5)
rest = 1200 * (octv - (a * cv + b))
print(' note  CV(V)    f(Hz)  target  error(cent)  after trim  saw min..max   Ic2(uA)  Vem')
for (name, c, fr, mn, mx, ic, em), h, k in zip(res, error, rest):
    print(f' {name:4s} {c:6.3f} {fr:8.2f} {F0 * 2 ** c:7.2f}   {h:+7.1f}     {k:+6.1f}    {mn:.3f}..{mx:.3f}  {ic * 1e6:6.2f}  {em:.3f}')
print(f'slope {a:.4f} octave/V (target 1),  C4 offset {1200 * b:+.1f} cent')
if len(sys.argv) > 4:
    rref, rsc = float(sys.argv[3]), float(sys.argv[4])
    # the slope follows Rsc (small divider ratio), the base pitch follows 1/Rref
    print(f'suggestion: RSC {rsc:.1f} -> {rsc / a:.1f},  RREF {rref:.0f} -> {rref * 2 ** b:.0f}  '
          '(the offset changes once the slope is fixed, a second round may be needed)')
t, i5 = window(d, 0.05, len(NOTES) * STEP, 'I(V5)')
print(f'5 V current mean {-time_avg(t, i5) * 1e3:.2f} mA, peak {-i5.min() * 1e3:.1f} mA')

fig, ax = plt.subplots(2, 2, figsize=(14, 8))
ax = ax.ravel()
k = 5
t, x, xb, rs = window(d, k * STEP + 0.05, k * STEP + 0.05 + 4 / f[k], 'V(saw_l)', 'V(sawb_l)', 'V(rs_l)')
ax[0].plot((t - t[0]) * 1e3, x, label='V(saw_l) sawtooth')
ax[0].plot((t - t[0]) * 1e3, rs, lw=0.7, label='V(rs_l) 74HC14 output')
ax[0].set_title(f'1) C5 ({f[k]:.1f} Hz), the current discharges C and the 74HC14 recharges it quickly')
ax[0].set_xlabel('ms')
ax[0].legend()
ax[1].plot(cv, error, 'o-', label='raw (no trim)')
ax[1].plot(cv, rest, 's-', label='after trim (slope and offset corrected)')
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_xlabel('CV (V)')
ax[1].set_ylabel('cent')
ax[1].legend()
ax[1].set_title('2) Pitch error')
t, cvv, ic = window(d, 0, len(NOTES) * STEP, 'V(cv_l)', 'Ic(Q2_l)')
ax[2].semilogy(t, ic * 1e6)
ax[2].set_title('3) Q2 collector current (log), it doubles for every volt')
ax[2].set_xlabel('s')
ax[2].set_ylabel('uA')
ax2 = ax[2].twinx()
ax2.plot(t, cvv, 'r', lw=0.7)
ax2.set_ylabel('CV (V)', color='r')
k = 11
t, x = window(d, k * STEP + 0.05, k * STEP + 0.05 + 3 / f[k], 'V(saw_l)')
ax[3].plot((t - t[0]) * 1e3, x)
ax[3].set_title(f'4) C7 ({f[k]:.0f} Hz), the reset time becomes part of the period')
ax[3].set_xlabel('ms')
fig.tight_layout()
fig.savefig(png, dpi=105)
