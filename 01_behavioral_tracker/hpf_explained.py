"""What does the high-pass filter of the hi-hat (Chp 2.2n + Rhp 10k) do? Pure numpy, no simulation needed.

usage: python hpf_explained.py [png]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PNG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'docs', 'images', 'hpf_explained.png')
R, C = 10e3, 2.2e-9
tau = R * C
fc = 1 / (2 * np.pi * tau)
dt = 0.2e-6
t = np.arange(0, 0.012, dt)


def hpf(x, step=dt):
    """First-order CR filter, exact discrete form of y = tau*d(x-y)/dt, y[n] = a*(y[n-1] + x[n] - x[n-1])"""
    a = tau / (tau + step)
    y = np.zeros_like(x)
    for n in range(1, len(x)):
        y[n] = a * (y[n - 1] + x[n] - x[n - 1])
    return y


freqs = (205.3, 304.4, 369.6, 522.7, 540, 800)
sq = [np.sign(np.sin(2 * np.pi * f * t)) for f in freqs]
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
fig, ax = plt.subplots(3, 2, figsize=(14, 12))
ax = ax.ravel()

# 1) the sum, the mean of six +-1 waves has 7 levels
mix = sum(sq) / 6
ax[0].plot(t * 1e3, mix, lw=0.8)
for lv in np.arange(-6, 7, 2) / 6:
    ax[0].axhline(lv, color='gray', lw=0.4, ls=':')
ax[0].set_title('1) hmix is the mean of 6 square waves\nit can only take 7 levels, +-1, +-2/3, +-1/3, 0')
ax[0].set_xlabel('ms')
ax[0].set_xlim(0, 12)

# 2) 522.7 and 540 Hz together beat at 17.3 Hz
t2 = np.arange(0, 0.2, 20e-6)
s = (np.sign(np.sin(2 * np.pi * 522.7 * t2)) + np.sign(np.sin(2 * np.pi * 540 * t2))) / 2
env = np.convolve(np.abs(s), np.ones(100) / 100, 'same')
ax[1].plot(t2 * 1e3, s, lw=0.3, label='(square 522.7 + square 540)/2')
ax[1].plot(t2 * 1e3, env, 'r', label='mean magnitude')
ax[1].set_title('2) Two close frequencies (522.7 and 540 Hz)\nreinforce and cancel each other 17.3 times a second (a beat, roughness)')
ax[1].set_xlabel('ms')
ax[1].legend(loc='upper right')

# 3) one square wave through the HPF
x = sq[0]
y = hpf(x)
ax[2].plot(t * 1e3, x, label='input, 205 Hz square')
ax[2].plot(t * 1e3, y, label='output, after the HPF')
ax[2].set_title('3) One square wave through the HPF\nthe flat parts vanish and a sharp spike stays at every edge')
ax[2].set_xlabel('ms')
ax[2].legend(loc='lower right')
ax[2].set_xlim(0, 12)

# 4) one edge up close
k = np.where((np.diff(x) > 0) & (t[:-1] > 1e-3))[0][0]
m = slice(k - 100, k + 600)
ax[3].plot((t[m] - t[k]) * 1e6, x[m], label='input')
ax[3].plot((t[m] - t[k]) * 1e6, y[m], label='output')
ax[3].axvline(tau * 1e6, color='k', ls='--', lw=0.8)
ax[3].text(tau * 1e6 + 2, 1.5, 'tau = RC = 22 us\n(the output falls to 1/e)')
ax[3].set_title('4) One edge up close\nthe capacitor passes the jump as it is, then charges through R')
ax[3].set_xlabel('us')
ax[3].legend(loc='lower right')

# 5) sines, gain and phase
for f, col in ((205.3, 'C0'), (fc, 'C1'), (30e3, 'C2')):
    T = 1 / f
    tt = np.arange(0, 6 * T, T / 400)
    xs = np.sin(2 * np.pi * f * tt)
    ys = hpf(xs, T / 400)
    sl = tt > 4 * T
    g = 1 / np.sqrt(1 + (fc / f) ** 2)
    ph = np.degrees(np.arctan(fc / f))
    ax[4].plot((tt[sl] - 4 * T) / T * 360, ys[sl], color=col, label=f'{f:.0f} Hz, gain x{g:.3f}, phase +{ph:.0f} degrees')
    ax[4].plot((tt[sl] - 4 * T) / T * 360, xs[sl], color=col, ls=':', lw=0.8)
ax[4].set_title('5) Sines (dotted = input)\nlow frequencies get smaller and shift up to 90 degrees AHEAD, they do not invert')
ax[4].set_xlabel('degrees (one period = 360)')
ax[4].legend(loc='lower left', fontsize=8)

# 6) Bode plot
f = np.logspace(1, 5, 400)
H = 1 / (1 - 1j * fc / f)
a6 = ax[5]
a6.semilogx(f, 20 * np.log10(np.abs(H)), label='gain (dB)')
a6.set_ylabel('dB')
a7 = a6.twinx()
a7.semilogx(f, np.degrees(np.angle(H)), 'C3', label='phase (degrees)')
a7.set_ylabel('degrees', color='C3')
a6.axvline(fc, color='k', ls='--', lw=0.8)
a6.axvline(205.3, color='gray', ls=':', lw=0.8)
a6.set_title('6) Bode plot\n7.2 kHz -3 dB, +45 degrees    205 Hz -31 dB, +88 degrees')
a6.set_xlabel('Hz')
a6.legend(loc='center left')
a7.legend(loc='center right')

fig.tight_layout()
fig.savefig(PNG, dpi=110)
print('fc', round(fc), 'tau us', round(tau * 1e6, 1))
