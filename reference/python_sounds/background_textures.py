# Background textures that can play forever (stereo, loopable).  python background_textures.py
#   texture_fm_metal.wav, texture_bowl.wav, texture_ringmod.wav, texture_wind.wav  (each LOOP seconds, seamless)
#   dark_synth_atmosphere.wav  the dark_synth piece with the textures underneath
#
# 1. FM metal drone  carrier fc, modulator fm = fc * 1.414 (irrational ratio -> inharmonic, metallic). Index moved by an LFO.
# 2. Bowed metal bowl  modal synthesis. Bowl modes 1 : 2.71 : 5.15 : 8.17 : 11.9 (high-Q resonators),
#    excited by slowly swelling noise, as if a bow is drawn.
# 3. Ring-mod 808 cluster  the 6 square wave ratios of the hi-hat (a G#7 chord), the pairs are multiplied, slow drift.
# 4. Dark wind  noise -> 3 slowly sweeping resonant band-pass filters (formants).
# Key A minor (matches dark_synth).
import os
import wave
import numpy as np
from scipy.signal import lfilter, butter

FS = 44100
LOOP = 16 * 4 * 60 / 132               # the same length as 16 bars of dark_synth (~29 s)
HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(11)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def timeline(n):
    return np.arange(n) / FS


def lfo(t, f, phase=0.0):
    return np.sin(2 * np.pi * f * t + phase)


def looped(f, length=LOOP, overlap=2.0):
    """render f(n) -> (l, r) for length + overlap, fold the tail softly onto the start, a seamless loop"""
    n = int(length * FS)
    m = int(overlap * FS)
    l, r = f(n + m)
    w = np.sin(np.linspace(0, np.pi / 2, m)) ** 2
    l[:m] = l[:m] * w + l[n:n + m] * (1 - w)
    r[:m] = r[:m] * w + r[n:n + m] * (1 - w)
    return l[:n], r[:n]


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


# ---------------------------------------------------------------- 1. FM metal drone
def fm_metal(n):
    t = timeline(n)
    l = np.zeros(n)
    r = np.zeros(n)
    # the LFO frequencies divide the loop length exactly, so the phase matches at the loop point
    for k, (m, gain) in enumerate(((45, 1.0), (52, 0.6), (57, 0.45), (64, 0.25))):   # A2 E3 A3 E4
        fc = hz(m)
        for chan, det in ((l, 1.0), (r, 2 ** (4 / 1200))):
            f = fc * det
            ind = 1.2 + 1.0 * lfo(t, (k + 1) / LOOP, k) + 0.6 * lfo(t, 3 / LOOP, 2 * k)
            chan += gain * np.sin(2 * np.pi * f * t + ind * np.sin(2 * np.pi * f * 1.414 * t))
    e = 0.75 + 0.25 * lfo(t, 2 / LOOP)
    return l * e, r * e


# ---------------------------------------------------------------- 2. bowed metal bowl (modal)
def bowl(n):
    t = timeline(n)
    modes = [(1.0, 1.0, 9000), (2.71, 0.55, 7000), (5.15, 0.3, 5000), (8.17, 0.16, 3500), (11.9, 0.08, 2500)]
    out = []
    for chan, f0 in ((0, hz(45)), (1, hz(45) * 2 ** (6 / 1200))):            # A2 bowl, the right one slightly off
        # bow, noise that swells and fades (2 strokes per loop)
        bow = RNG.standard_normal(n) * (0.55 + 0.45 * lfo(t, 2 / LOOP, chan * 1.3)) ** 2
        y = np.zeros(n)
        for ratio, gain, Q in modes:
            f = f0 * ratio
            if f > FS / 2.2:
                continue
            w = 2 * np.pi * f / FS
            rr = np.exp(-w / (2 * Q))                          # 2-pole resonator, bandwidth f/Q
            y += gain * lfilter([1 - rr], [1, -2 * rr * np.cos(w), rr * rr], bow)
        out.append(y)
    return out[0], out[1]


# ---------------------------------------------------------------- 2b. bowl set that follows the chords
ROOT = {57: 45, 53: 41, 50: 50, 52: 40}     # dark_synth chord root -> nearest bowl note to A2 (A2 F2 D3 E2)


def bowl_chords(n):
    """Every bar, the bowl tuned to the chord root is bowed, the previous bowl keeps ringing for a few seconds."""
    from dark_synth import CHORDS
    bar = LOOP / 16
    modes = [(1.0, 1.0, 2.5), (2.71, 0.55, 1.8), (5.15, 0.3, 1.2), (8.17, 0.16, 0.8), (11.9, 0.08, 0.5)]  # (ratio, gain, ring s)
    out = [np.zeros(n), np.zeros(n)]
    for chan in (0, 1):
        for root in sorted(set(ROOT.values())):
            # the bow of this bowl swells and fades only in the bars of its own chord
            bow = np.zeros(n)
            for o in range(int(np.ceil(n / FS / bar)) + 1):
                if ROOT[CHORDS[o % 4][0]] != root:
                    continue
                a = int(o * bar * FS)
                m = int(bar * FS * 1.05)
                if a >= n:
                    break
                tt = np.arange(min(m, n - a)) / FS
                bow[a:a + len(tt)] += np.sin(np.pi * np.minimum(tt / (bar * 1.05), 1)) ** 1.5
            bow *= RNG.standard_normal(n)
            f0 = hz(root) * (2 ** (6 / 1200) if chan else 1.0)
            for ratio, gain, tau in modes:
                f = f0 * ratio
                if f > FS / 2.2:
                    continue
                w = 2 * np.pi * f / FS
                rr = np.exp(-1 / (tau * FS))                   # the amplitude falls to 1/e in tau seconds
                # resonance gain ~ 1 / ((1-rr) * 2 sin w), normalised so that all bowls are equally loud
                out[chan] += gain * (1 - rr) * 2 * np.sin(w) * lfilter([1], [1, -2 * rr * np.cos(w), rr * rr], bow)
    return out[0], out[1]


# ---------------------------------------------------------------- 3. ring-mod 808 cluster
def ringmod(n):
    t = timeline(n)
    # 808 hat ratios (ratios of the same 6 frequencies as the hi-hat) -> moved to A, 2 octaves down
    ratio = np.array([1.0, 1.4983, 1.6818, 2.0, 1.8877, 2.9966]) * hz(45) / 1.0

    def square(f, phase):
        p = (np.cumsum(f) / FS + phase) % 1.0
        return np.where(p < 0.5, 1.0, -1.0)
    out = []
    for chan in (0, 1):
        sq = [square(o * (1 + 0.004 * lfo(t, (i + 1) / LOOP, i + chan)), RNG.random()) for i, o in enumerate(ratio)]
        y = sq[0] * sq[3] + sq[1] * sq[4] + sq[2] * sq[5]                         # ring modulation (product)
        b, a = butter(2, [300 / (FS / 2), 2500 / (FS / 2)], 'band')
        y = lfilter(b, a, y)
        y = lfilter(*butter(1, 1200 / (FS / 2)), y)
        out.append(y * (0.6 + 0.4 * lfo(t, 1 / LOOP, chan * np.pi)))
    return out[0], out[1]


# ---------------------------------------------------------------- 4. dark wind
def wind(n):
    t = timeline(n)
    out = []
    for chan in (0, 1):
        x = RNG.standard_normal(n)
        y = np.zeros(n)
        for k, (f0, dev) in enumerate(((180, 0.5), (420, 0.6), (900, 0.5))):
            # time-varying band-pass, coefficients updated in blocks of 100 ms
            fc = f0 * 2 ** (dev * lfo(t, (k + 1) / LOOP, k * 2 + chan))
            B = 4410
            zi = np.zeros(2)
            for s in range(0, n, B):
                e = min(s + B, n)
                f = fc[s]
                w = 2 * np.pi * f / FS
                rr = np.exp(-w / (2 * 12))
                yb, zi = lfilter([1 - rr], [1, -2 * rr * np.cos(w), rr * rr], x[s:e], zi=zi)
                y[s:e] += yb
        out.append(y * (0.7 + 0.3 * lfo(t, 3 / LOOP, chan)))
    return out[0], out[1]


if __name__ == '__main__':
    import time
    textures = {}
    for name, f in (('fm_metal', fm_metal), ('bowl', bowl), ('bowl_chords', bowl_chords), ('ringmod', ringmod), ('wind', wind)):
        t0 = time.time()
        l, r = normalize(*looped(f))
        textures[name] = (l, r)
        save(f'texture_{name}.wav', l, r)
        print(f'{name:11s} {time.time() - t0:.1f} s')
    # the piece + textures
    import dark_synth as D
    w = wave.open(os.path.join(HERE, 'dark_synth.wav'))
    x = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, 2) / 32768
    N = len(x)
    L, R = x[:, 0].copy(), x[:, 1].copy()
    BAR = D.BAR

    def add(d, from_bar, gain):                                 # add the texture from from_bar on, opening over 2 s
        l, r = d
        a = int(from_bar * BAR * FS)
        n = N - a
        reps = int(np.ceil(n / len(l)))
        ll = np.tile(l, reps)[:n]
        rr = np.tile(r, reps)[:n]
        g = np.minimum(np.arange(n) / (2 * FS), 1) * gain
        g *= np.minimum((N - a - np.arange(n)) / (2.5 * FS), 1)   # fade out at the end
        L[a:] += ll * g
        R[a:] += rr * g
    # levels relative to the piece, bowl -12, wind -16, fm -15, ringmod -17 dB (set by measurement)
    add(textures['wind'], 0, 0.34)
    add(textures['bowl_chords'], 0, 0.31)   # the bowl set that follows the chords in place of the fixed bowl
    add(textures['fm_metal'], 4, 0.32)
    add(textures['ringmod'], 8, 0.5)
    m = max(np.abs(L).max(), np.abs(R).max())
    save('dark_synth_atmosphere.wav', L / m * 0.89, R / m * 0.89)
    print('dark_synth_atmosphere.wav')
