"""Plots of the single-voice schematics (lead_voice, kick_voice, hihat_voice) from their LTspice .raw files.

usage: python voice_plots.py [raw_folder] [png_folder]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def read_raw(fn):
    b = open(fn, 'rb').read()
    key = 'Binary:\n'.encode('utf-16le')
    i = b.find(key)
    h = b[:i].decode('utf-16le')
    data = b[i + len(key):]
    nv = int(h.split('No. Variables:')[1].split()[0])
    npnt = int(h.split('No. Points:')[1].split()[0])
    names = [line.split('\t')[2] for line in h.split('Variables:\n')[1].strip().split('\n')[:nv]]
    dt = np.dtype([('t', '<f8')] + [(n, '<f4') for n in names[1:]])
    d = np.frombuffer(data, dt, count=npnt)
    out = {n.lower(): d[n].astype(float) for n in names[1:]}
    out['t'] = np.abs(d['t'])
    return out


def window(d, a, b, *keys):
    m = (d['t'] >= a) & (d['t'] <= b)
    return [d['t'][m]] + [d[k.lower()][m] for k in keys]


def frequency(t, x, level):
    up = np.where((x[:-1] < level) & (x[1:] >= level))[0]
    return (len(up) - 1) / (t[up[-1]] - t[up[0]]) if len(up) > 2 else float('nan')


RAW = sys.argv[1] if len(sys.argv) > 1 else HERE
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'docs', 'images')
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})

# ---------------- LEAD ----------------
d = read_raw(os.path.join(RAW, 'lead_voice.raw'))
fig, ax = plt.subplots(3, 2, figsize=(13, 10))
ax = ax.ravel()
t, cv, g = window(d, 0, 1.3, 'V(cv)', 'V(gate)')
ax[0].plot(t, cv, label='V(cv) pitch')
ax[0].plot(t, g, label='V(gate) key', alpha=0.7)
ax[0].set_title('1) Control, cv (1 V/octave) and gate')
ax[0].set_xlabel('s')
ax[0].set_ylabel('V')
ax[0].legend()
names = ['C4', 'E4', 'G4', 'C5']
fs = []
for i in range(4):
    tt, o = window(d, i * 0.25 + 0.02, i * 0.25 + 0.17, 'V(osc)')
    fs.append(frequency(tt, o, 0.5))
t, o, k = window(d, 0.27, 0.29, 'V(osc)', 'V(k)')
ax[1].plot(t * 1e3, o, label='V(osc) capacitor')
ax[1].plot(t * 1e3, k, label='V(k) Schmitt', alpha=0.7)
ax[1].set_title('2) VCO, C1 charges (ramp) and discharges at the threshold (E4, %.1f Hz)' % fs[1])
ax[1].set_xlabel('ms')
ax[1].legend(loc='upper right')
tt, o, k = window(d, 0.27, 0.29, 'V(osc)', 'V(k)')
j = np.where((k[:-1] < 0.5) & (k[1:] >= 0.5))[0][0]
t0 = tt[j]
t, o, k, ibd, ibe = window(d, t0 - 3e-6, t0 + 8e-6, 'V(osc)', 'V(k)', 'I(Bd)', 'I(Bexp)')
ax[2].plot((t - t0) * 1e6, o, label='V(osc)')
ax[2].plot((t - t0) * 1e6, k, label='V(k)')
a2 = ax[2].twinx()
a2.plot((t - t0) * 1e6, ibd * 1e3, 'r', label='I(Bd) discharge')
a2.set_ylabel('mA', color='r')
ax[2].set_title('3) The discharge up close, Bd sinks %.1f mA while Bexp charges with only %.1f uA'
                % (ibd.max() * 1e3, abs(ibe).mean() * 1e6))
ax[2].set_xlabel('us')
ax[2].legend(loc='upper left')
a2.legend(loc='upper right')
t, z, g = window(d, 0, 1.3, 'V(env)', 'V(gate)')
ax[3].plot(t, g, alpha=0.4, label='V(gate)')
ax[3].plot(t, z, label='V(env)')
ax[3].set_title('4) Envelope, attack 8 ms, release 90 ms, peak %.2f V' % z.max())
ax[3].set_xlabel('s')
ax[3].legend()
t, v, c = window(d, 0.27, 0.285, 'V(vca)', 'V(out)')
ax[4].plot(t * 1e3, v, label='V(vca) centred sawtooth x envelope')
ax[4].plot(t * 1e3, c, label='V(out) after the RC')
ax[4].set_title('5) VCA + low-pass filter, the sharp corner gets rounded')
ax[4].set_xlabel('ms')
ax[4].legend(loc='upper right')
t, c = window(d, 0, 1.3, 'V(out)')
ax[5].plot(t, c, lw=0.3)
ax[5].set_title('6) Output (lead.wav), every note follows the envelope')
ax[5].set_xlabel('s')
fig.suptitle('LEAD VOICE  measured frequencies ' + ', '.join(f'{n} {f:.1f} Hz' for n, f in zip(names, fs)))
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'lead_voice.png'), dpi=110)
plt.close(fig)
print('lead f', [round(f, 2) for f in fs], 'envelope max', round(z.max(), 3), 'Bd max mA', round(ibd.max() * 1e3, 2))

# ---------------- KICK ----------------
d = read_raw(os.path.join(RAW, 'kick_voice.raw'))
fig, ax = plt.subplots(3, 1, figsize=(12, 10))
t, g, kk = window(d, 0, 1.5, 'V(gate)', 'V(kick)')
ax[0].plot(t, kk, lw=0.6, label='V(kick)')
ax[0].plot(t, g * 0.3, label='V(gate) (x0.3)')
ax[0].set_title('1) A hit every 0.5 s, the tank rings and dies out')
ax[0].set_xlabel('s')
ax[0].legend()
t, kk, il, ic, ir = window(d, 0, 0.12, 'V(kick)', 'I(Lk)', 'I(Ck)', 'I(Rk)')
fk = frequency(t, kk, 0.0)
ax[1].plot(t * 1e3, kk, label='V(kick)')
a2 = ax[1].twinx()
a2.plot(t * 1e3, il * 1e3, 'r', lw=0.8, label='I(Lk)')
a2.plot(t * 1e3, ic * 1e3, 'g', lw=0.8, label='I(Ck)')
a2.set_ylabel('mA')
ax[1].set_title('2) First 120 ms, the L and C currents are in antiphase and the energy moves between them (f = %.1f Hz)' % fk)
ax[1].set_xlabel('ms')
ax[1].legend(loc='upper left')
a2.legend(loc='upper right')
t, kk = window(d, 0.008, 0.45, 'V(kick)')
pk = np.where((kk[1:-1] > kk[:-2]) & (kk[1:-1] > kk[2:]) & (kk[1:-1] > 0))[0] + 1
tp, vp = t[pk], kk[pk]
fit = np.polyfit(tp[1:], np.log(vp[1:]), 1)
tau = -1 / fit[0]
ax[2].semilogy(tp * 1e3, vp, 'o-', ms=3)
ax[2].set_title('3) Peak values on a log axis, a straight line means exponential decay, tau = %.0f ms' % (tau * 1e3))
ax[2].set_xlabel('ms')
ax[2].set_ylabel('V')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'kick_voice.png'), dpi=110)
plt.close(fig)
print('kick f', round(fk, 2), 'tau ms', round(tau * 1e3, 1), 'peak', round(vp.max(), 3))

# ---------------- HAT ----------------
d = read_raw(os.path.join(RAW, 'hihat_voice.raw'))
fig, ax = plt.subplots(3, 2, figsize=(13, 10))
ax = ax.ravel()
t, h0, h5 = window(d, 0.1, 0.11, 'V(h0)', 'V(h5)')
ax[0].plot(t * 1e3, h0, label='Bh0 205 Hz')
ax[0].plot(t * 1e3, h5, label='Bh5 800 Hz', alpha=0.7)
ax[0].set_title('1) Two of the sources, square waves')
ax[0].set_xlabel('ms')
ax[0].legend()
t, hm, hp = window(d, 0.1, 0.11, 'V(hmix)', 'V(hhp)')
ax[1].plot(t * 1e3, hm, label='V(hmix) sum')
ax[1].plot(t * 1e3, hp, label='V(hhp) after the filter')
ax[1].set_title('2) The sum is a staircase, the HPF keeps only the edges')
ax[1].set_xlabel('ms')
ax[1].legend()
t, hm, hp = window(d, 0.0, 1.0, 'V(hmix)', 'V(hhp)')
tu = np.linspace(0.0, 1.0, 2 ** 17)
fsamp = 1 / (tu[1] - tu[0])
ref = None
for x, lab in ((hm, 'hmix (before the filter)'), (hp, 'hhp (after the filter)')):
    xu = np.interp(tu, t, x)
    S = np.abs(np.fft.rfft(xu * np.hanning(len(xu))))
    f = np.fft.rfftfreq(len(xu), 1 / fsamp)
    ref = S.max() if ref is None else ref
    ax[2].semilogx(f[1:], 20 * np.log10(S[1:] / ref + 1e-9), lw=0.5, label=lab)
ax[2].axvline(7234, color='k', ls='--', lw=0.8)
ax[2].set_xlim(100, 30000)
ax[2].set_ylim(-100, 5)
ax[2].set_title('3) Spectrum (same reference), ~30 dB less around 205 Hz, the upper harmonics stay')
ax[2].set_xlabel('Hz')
ax[2].set_ylabel('dB')
ax[2].legend()
t, g, z = window(d, 0, 0.3, 'V(gate)', 'V(env)')
ax[3].plot(t * 1e3, g, alpha=0.4, label='V(gate)')
ax[3].plot(t * 1e3, z, label='V(env)')
ax[3].set_title('4) Envelope, 4 ms hit, 0.5 ms attack, 25 ms decay')
ax[3].set_xlabel('ms')
ax[3].legend()
t, c = window(d, 0, 0.3, 'V(audio)')
ax[4].plot(t * 1e3, c, lw=0.3)
ax[4].set_title('5) Output (hat.wav), short "ts ts ts" bursts')
ax[4].set_xlabel('ms')
t, c = window(d, 0.0049, 0.0129, 'V(audio)')
ax[5].plot(t * 1e3, c, lw=0.6)
ax[5].set_title('6) One hit up close, a metallic wave that looks like noise')
ax[5].set_xlabel('ms')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'hihat_voice.png'), dpi=110)
plt.close(fig)
print('hat peak', round(np.abs(c).max(), 3))
