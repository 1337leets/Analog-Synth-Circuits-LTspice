# Textures that follow a chord chart (general versions).
#   chart = [(start s, length s, [root, chord notes...]) ...]   (MIDI note numbers)
#   Every generator is f(chart, n) -> (left, right), n samples.
#   python chord_textures.py -> texture_*_chords.wav (dark_synth chords, looping) + dark_synth_atmosphere_chords.wav
#
# Chord changes   separate voices (FM, bowl)     -> the windows overlap (crossfade, the sum is 1)
#                 continuous voices (ringmod, wind) -> the frequency glides slowly to the new chord
import os
import wave
import numpy as np
from scipy.signal import lfilter, butter

FS = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(23)


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


def window(n, t0, dur, x):
    """Window of the chord from t0 to t0+dur, soft edges 2x long (sums to 1 with the neighbour windows)"""
    t = np.arange(n) / FS
    rise = np.clip((t - (t0 - x)) / (2 * x), 0, 1)
    fall = np.clip(((t0 + dur + x) - t) / (2 * x), 0, 1)
    return np.sin(np.pi / 2 * np.minimum(rise, fall)) ** 2


def gliding(chart, n, pick, glide=0.3):
    """one value per chord (pick(chord) -> Hz) -> an array that glides smoothly"""
    v = np.full(n, pick(chart[0][2]))
    for t0, d, ch in chart:
        a = int(max(t0, 0) * FS)
        if a < n:
            v[a:] = pick(ch)
    a = np.exp(-1 / (glide * FS))
    return lfilter([1 - a], [1, -a], v, zi=[v[0] * a])[0]


# ---------------------------------------------------------------- FM metal drone
def fm_drone(chart, n, gains=(1.0, 0.6, 0.45, 0.3), x=None):
    t = np.arange(n) / FS
    l = np.zeros(n)
    r = np.zeros(n)
    ind = 1.2 + 0.9 * np.sin(2 * np.pi * t / 23.0) + 0.5 * np.sin(2 * np.pi * t / 9.7 + 1)
    for t0, d, ch in chart:
        xx = x or min(1.5, 0.35 * d)
        w = window(n, t0, d, xx)
        k = w > 1e-4
        if not k.any():
            continue
        tk = t[k]
        for g, m in zip(gains, ch):
            for chan, det in ((l, 1.0), (r, 2 ** (4 / 1200))):
                f = float(hz(m)) * det
                chan[k] += g * w[k] * np.sin(2 * np.pi * f * tk + ind[k] * np.sin(2 * np.pi * f * 1.414 * tk))
    return l, r


# ---------------------------------------------------------------- set of tuned bowls
def bowl_set(chart, n, ring=2.5, det_c=6.0, overlap=0.3, overlap_max=1.0, power=1.5, modes=None):
    """overlap is the bow crossfade (ratio of the chord length, at most overlap_max s), power shapes the bow swell"""
    # (ratio, gain, ring factor). A mode that rings shorter is narrow-band noise that fluctuates faster.
    modes = modes or [(1.0, 1.0, 1.0), (2.71, 0.55, 0.72), (5.15, 0.3, 0.48), (8.17, 0.16, 0.32), (11.9, 0.08, 0.2)]
    out = [np.zeros(n), np.zeros(n)]
    roots = sorted(set(ch[0] for _, _, ch in chart))
    for chan in (0, 1):
        for root in roots:
            bow = np.zeros(n)
            for t0, d, ch in chart:
                if ch[0] == root:
                    bow += window(n, t0, d, min(overlap_max, overlap * d)) ** power
            if not bow.any():
                continue
            bow *= RNG.standard_normal(n)
            f0 = float(hz(root)) * (2 ** (det_c / 1200) if chan else 1.0)
            for ratio, gain, tk in modes:
                f = f0 * ratio
                if f > FS / 2.2:
                    continue
                w = 2 * np.pi * f / FS
                rr = np.exp(-1 / (ring * tk * FS))
                out[chan] += gain * (1 - rr) * 2 * np.sin(w) * lfilter([1], [1, -2 * rr * np.cos(w), rr * rr], bow)
    return out[0], out[1]


# ---------------------------------------------------------------- ring-mod 808 cluster (glides to the root)
def ringmod(chart, n):
    t = np.arange(n) / FS
    ratio = np.array([1.0, 1.4983, 1.6818, 2.0, 1.8877, 2.9966])
    fk = gliding(chart, n, lambda ch: float(hz(ch[0])), 0.25)
    out = []
    for chan in (0, 1):
        sq = []
        for i, o in enumerate(ratio):
            f = o * fk * (1 + 0.004 * np.sin(2 * np.pi * t / (7 + 3 * i) + i + chan))
            p = (np.cumsum(f) / FS + RNG.random()) % 1.0
            sq.append(np.where(p < 0.5, 1.0, -1.0))
        y = sq[0] * sq[3] + sq[1] * sq[4] + sq[2] * sq[5]
        y = lfilter(*butter(2, [300 / (FS / 2), 2500 / (FS / 2)], 'band'), y)
        y = lfilter(*butter(1, 1200 / (FS / 2)), y)
        out.append(y * (0.7 + 0.3 * np.sin(2 * np.pi * t / 13 + chan * np.pi)))
    return out[0], out[1]


# ---------------------------------------------------------------- pitched wind
def wind(chart, n, narrow=3.0, wide=1.0):
    """noise -> 3 narrow bands (on the chord notes, moved to ~300-1000 Hz, gliding) + 1 wide sweeping formant"""
    t = np.arange(n) / FS
    out = []

    def fold(m):
        f = float(hz(m))
        while f < 300:
            f *= 2
        while f > 1000:
            f /= 2
        return f
    for chan in (0, 1):
        x = RNG.standard_normal(n)
        y = np.zeros(n)
        bands = [(gliding(chart, n, lambda ch, j=j: fold(ch[1 + j % (len(ch) - 1)]), min(1.2, 0.15 * chart[0][1])), 40, narrow)
                 for j in range(3)]
        bands.append((300 * 2 ** (0.8 * np.sin(2 * np.pi * t / 17 + chan)), 5, wide))
        for fc, Q, g in bands:
            B = 2205
            zi = np.zeros(2)
            for s in range(0, n, B):
                e = min(s + B, n)
                w = 2 * np.pi * fc[s] / FS
                rr = np.exp(-w / (2 * Q))
                yb, zi = lfilter([1 - rr], [1, -2 * rr * np.cos(w), rr * rr], x[s:e], zi=zi)
                y[s:e] += g * yb
        out.append(y * (0.7 + 0.3 * np.sin(2 * np.pi * t / 11 + 2 * chan)))
    return out[0], out[1]


# ---------------------------------------------------------------- soft FM bells
def bells(chart, n, t_start, t_end, spacing=9.0, rng=None):
    """sparse FM bell strikes (carrier to modulator 1 to 3.5). Soft, index 1.2..2.5, 10 ms attack,
    4 kHz low-pass. On average one every 'spacing' seconds, from the upper chord notes, random stereo position."""
    rng = rng or np.random.default_rng(5)
    l = np.zeros(n)
    r = np.zeros(n)
    t = t_start + rng.uniform(0, spacing / 2)

    def chord(t):
        for t0, d, ch in chart:
            if t0 <= t < t0 + d:
                return ch
        return chart[-1][2]
    while t < t_end:
        ch = chord(t)
        m = rng.choice(ch[2:]) + 12
        f = float(hz(m))
        k = int(7 * FS)
        tt = np.arange(k) / FS
        ind = 1.2 + 1.3 * np.exp(-tt / 1.0)
        y = np.sin(2 * np.pi * f * tt + ind * np.sin(2 * np.pi * 3.5 * f * tt)) * np.exp(-tt / 4.0) * np.minimum(tt / 0.01, 1)
        y *= rng.uniform(0.6, 1.0)
        p = rng.uniform(0.2, 0.8)
        a = int(t * FS)
        b = min(a + k, n)
        l[a:b] += y[:b - a] * np.sqrt(1 - p)
        r[a:b] += y[:b - a] * np.sqrt(p)
        t += spacing * rng.uniform(0.6, 1.4)
    b_, a_ = butter(2, 4000 / (FS / 2))
    return lfilter(b_, a_, l), lfilter(b_, a_, r)


# ---------------------------------------------------------------- helpers
def make_loop(f, chart, T, overlap=0.05):
    """looping texture, render the chart 3 times and keep the middle one, crossfade the seam with the start of the 3rd"""
    n = int(T * FS)
    c3 = [(t0 + k * T, d, ch) for k in range(3) for t0, d, ch in chart]
    l, r = f(c3, 3 * n)
    m = int(overlap * FS)
    w = np.linspace(0, 1, m)

    def cut(x):
        y = x[n:2 * n].copy()
        y[:m] = y[:m] * w + x[2 * n:2 * n + m] * (1 - w)
        return y
    return cut(l), cut(r)


def normalize(l, r, peak=0.7):
    m = max(np.abs(l).max(), np.abs(r).max())
    return l / m * peak, r / m * peak


def save(fn, l, r):
    w = wave.open(os.path.join(HERE, fn), 'wb')
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(FS)
    w.writeframes((np.clip(np.stack([l, r], 1), -1, 1) * 32767).astype('<i2').tobytes())
    w.close()


def load(fn):
    w = wave.open(os.path.join(HERE, fn))
    x = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, 2) / 32768
    return x[:, 0].copy(), x[:, 1].copy()


if __name__ == '__main__':
    import time
    import dark_synth as D
    # dark_synth chords Am F Dm E (root near A2) + chord notes for the FM
    ROOT = {57: 45, 53: 41, 50: 50, 52: 40}
    chart = []
    for o in range(16):
        root, iv = D.CHORDS[o % 4]
        k = ROOT[root]
        chart.append((o * D.BAR, D.BAR, [k, k + 7, k + 12 + iv[1], k + 19]))     # root, fifth, upper third, upper fifth
    T = 16 * D.BAR
    tex = {}
    for name, f in (('fm_metal', fm_drone), ('bowls', bowl_set), ('ringmod', ringmod), ('wind', wind)):
        t0 = time.time()
        l, r = normalize(*make_loop(f, chart, T))
        tex[name] = (l, r)
        save(f'texture_{name}_chords.wav', l, r)
        print(f'{name:9s} chords {time.time() - t0:.1f} s')
    L, R = load('dark_synth.wav')
    N = len(L)

    def add(d, from_bar, gain):
        l, r = d
        a = int(from_bar * D.BAR * FS)
        n = N - a
        reps = int(np.ceil(n / len(l)))
        ll = np.tile(l, reps)[:n]
        rr = np.tile(r, reps)[:n]
        g = np.minimum(np.arange(n) / (2 * FS), 1) * gain * np.minimum((N - a - np.arange(n)) / (2.5 * FS), 1)
        L[a:] += ll * g
        R[a:] += rr * g
    add(tex['wind'], 0, 0.34)
    add(tex['bowls'], 0, 0.31)
    add(tex['fm_metal'], 4, 0.32)
    add(tex['ringmod'], 8, 0.5)
    m = max(np.abs(L).max(), np.abs(R).max())
    save('dark_synth_atmosphere_chords.wav', L / m * 0.89, R / m * 0.89)
    print('dark_synth_atmosphere_chords.wav')
