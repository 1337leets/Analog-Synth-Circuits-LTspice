# Short ambient piece, all textures + sparse FM bells + a long reverb.  python ambience.py -> ambience.wav, ambience.png
#   Chords (9 s each) Am(add9) - Fmaj7 - C(add9) - Em7, 4 rounds = 144 s + tail
#   The layers come in and leave in turn, wind -> bowl set -> FM drone -> bells -> ring-mod -> thinning out
import os
import time
import numpy as np
from scipy.signal import lfilter, butter
from chord_textures import FS, fm_drone, bowl_set, ringmod, wind, save, HERE, bells as soft_bells

RNG = np.random.default_rng(5)
CHORDS = [[45, 52, 60, 64, 71],      # Am(add9)  A2 E3 C4 E4 B4
          [41, 48, 57, 60, 64],      # Fmaj7     F2 C3 A3 C4 E4
          [48, 55, 62, 64, 67],      # C(add9)   C3 G3 D4 E4 G4
          [40, 47, 55, 59, 62]]      # Em7       E2 B2 G3 B3 D4
CHORD_LEN = 9.0
ROUNDS = 4
TAIL = 10.0
T = ROUNDS * 4 * CHORD_LEN + TAIL
N = int(T * FS)
CHART = [(i * CHORD_LEN, CHORD_LEN, CHORDS[i % 4]) for i in range(ROUNDS * 4)]


def curve(points):
    """[(time s, gain)] -> gain per sample (linear, squared for smoothness)"""
    t = np.arange(N) / FS
    z, g = zip(*points)
    return np.interp(t, z, g) ** 2


def bells():
    """sparse FM bell strikes, carrier to modulator 1 to 3.5, index and amplitude decay, random position"""
    l = np.zeros(N)
    r = np.zeros(N)
    t = 45.0
    while t < 130:
        ch = CHORDS[int(t // CHORD_LEN) % 4]
        m = RNG.choice(ch[2:]) + 12
        f = 440 * 2 ** ((m - 69) / 12)
        n = int(6 * FS)
        tt = np.arange(n) / FS
        ind = 0.3 + 3.5 * np.exp(-tt / 0.6)
        y = np.sin(2 * np.pi * f * tt + ind * np.sin(2 * np.pi * 3.5 * f * tt)) * np.exp(-tt / 3.0) * np.minimum(tt / 0.003, 1)
        y *= RNG.uniform(0.5, 1.0)
        p = RNG.uniform(0.15, 0.85)
        a = int(t * FS)
        b = min(a + n, N)
        l[a:b] += y[:b - a] * np.sqrt(1 - p)
        r[a:b] += y[:b - a] * np.sqrt(p)
        t += RNG.exponential(3.2) + 0.8
    return l, r


def long_reverb(x, right=False, feedback=0.92):
    """Schroeder reverb with a long tail (~8 s), 4 combs (block computed) + 2 all-pass + 40 ms pre-delay"""
    x = np.concatenate([np.zeros(int(0.04 * FS)), x])[:len(x)]
    x = lfilter(*butter(1, 3000 / (FS / 2)), x)
    y = np.zeros_like(x)
    for L in ((3557, 3617, 3491, 3422) if not right else (3580, 3640, 3514, 3445)):
        c = np.zeros_like(x)
        for s in range(0, len(x), L):
            e = min(s + L, len(x))
            c[s:e] = x[s:e] + (feedback * c[s - L:e - L] if s >= L else 0)
        y += c
    for L, g in ((225, 0.7), (556, 0.7)) if not right else ((248, 0.7), (579, 0.7)):
        b = np.zeros(L + 1)
        b[0] = -g
        b[L] = 1
        a = np.zeros(L + 1)
        a[0] = 1
        a[L] = -g
        y = lfilter(b, a, y)
    return y


def rms1(l, r):
    s = np.sqrt(0.5 * (l.std() ** 2 + r.std() ** 2))
    return l / s, r / s


if __name__ == '__main__':
    t0 = time.time()
    # (name, generator, level dB, fade in/out curve)
    LAYERS = [('wind', lambda: wind(CHART, N), -18, [(0, 0), (12, 1), (126, 1), (150, 0.6), (T, 0)]),
              ('bowls', lambda: bowl_set(CHART, N, 3.5), -12, [(0, 0), (9, 0), (14, 1), (144, 1), (T, 0)]),
              ('fm', lambda: fm_drone(CHART, N), -15, [(0, 0), (27, 0), (36, 1), (126, 1), (140, 0), (T, 0)]),
              # peak level. An earlier try at -14 dB rms with a bell every 4 s was too dense and noisy
              ('bells', lambda: soft_bells(CHART, N, 45, 130, 9.0), -16, [(0, 1), (T, 1)]),
              ('ringmod', lambda: ringmod(CHART, N), -21, [(0, 0), (72, 0), (81, 1), (108, 1), (117, 0), (T, 0)])]
    L = np.zeros(N)
    R = np.zeros(N)
    SL = np.zeros(N)
    SR = np.zeros(N)
    send = dict(wind=0.2, bowls=0.5, fm=0.4, bells=0.9, ringmod=0.6)
    for name, f, db, pts in LAYERS:
        l, r = f()
        if name == 'bells':                  # sparse signal, normalising to rms makes the peaks huge -> use the peak
            m = max(np.abs(l).max(), np.abs(r).max())
            l, r = l / m, r / m
        else:
            l, r = rms1(l, r)
        g = curve(pts) * 10 ** (db / 20)
        L += l * g
        R += r * g
        SL += l * g * send[name]
        SR += r * g * send[name]
        print(f'{name:8s} {time.time() - t0:.1f} s')
    yl = long_reverb(SL)
    yr = long_reverb(SR, True)
    k = np.sqrt(np.mean(SL ** 2) / np.mean(yl ** 2))             # reverb level = level of the send
    L = np.tanh(1.1 * (L + 0.8 * k * yl))
    R = np.tanh(1.1 * (R + 0.8 * k * yr))
    m = max(np.abs(L).max(), np.abs(R).max())
    L, R = L / m * 0.89, R / m * 0.89
    save('ambience.wav', L, R)
    print(f'ambience.wav {T:.0f} s of audio, {time.time() - t0:.1f} s to compute, '
          f'rms {20 * np.log10(np.sqrt(0.5 * (L.std() ** 2 + R.std() ** 2))):.1f} dBFS')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.specgram(0.5 * (L + R), NFFT=4096, Fs=FS, noverlap=3072, cmap='magma', vmin=-120)
    ax.set_yscale('symlog', linthresh=200)
    ax.set_ylim(40, 12000)
    for z, s in ((0, 'wind'), (9, 'bowl set'), (27, 'FM drone'), (45, 'bells'), (72, 'ring-mod'), (117, 'thinning out')):
        ax.axvline(z, color='w', lw=0.6)
        ax.text(z + 0.8, 7000, s, color='w', fontsize=8)
    ax.set_xlabel('s')
    ax.set_ylabel('Hz')
    ax.set_title('ambience.wav  (Am(add9) - Fmaj7 - C(add9) - Em7, 9 s per chord)')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'ambience.png'), dpi=100)
