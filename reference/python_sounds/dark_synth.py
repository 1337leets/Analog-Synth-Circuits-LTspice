# Dark synth try (in the style of dark synthwave), arpeggio + bass + pad + drums, stereo.  python dark_synth.py
#   -> dark_arpeggio.wav (the arpeggio instrument alone, dry), dark_synth.wav (the whole piece, stereo)
#
# The arpeggio voice is a bigger version of the analog lead
#   3 saws (0, +9, -11 cent, left = 0 & +9, right = 0 & -11) -> 4-pole tanh filter (two of our OTA stages,
#   could be made analog with 2x LM13700) + resonance feedback -> VCA envelope.
# Harmony A harmonic minor  Am - F - Dm - E  (the G# of E major gives the dark colour), 132 BPM, 16th note arpeggio.
import math
import os
import wave
import numpy as np
from scipy.signal import lfilter, butter

FS = 44100
BPM = 132
S16 = 60 / BPM / 4                     # length of a 16th note
BAR = 16 * S16
BARS = 16
LENGTH = BARS * BAR + 3.0              # reverb tail at the end
N = int(LENGTH * FS)
RNG = np.random.default_rng(7)
HERE = os.path.dirname(os.path.abspath(__file__))


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


CHORDS = [(57, [0, 3, 7]), (53, [0, 4, 7]), (50, [0, 3, 7]), (52, [0, 4, 7])]   # Am F Dm E (root MIDI, intervals)
PATTERN_A = [0, 1, 2, 3, 2, 1, 0, 1, 0, 1, 2, 3, 4, 3, 2, 1]
PATTERN_B = [0, 2, 4, 5, 6, 5, 4, 2, 1, 3, 5, 6, 5, 3, 1, 3]


# ---------------------------------------------------------------- oscillators
def saw(f, f0=0.0):
    """polyBLEP sawtooth, f is an array of frequencies, one per sample"""
    p = (np.cumsum(f / FS) + f0) % 1.0
    dt = f / FS
    y = 2 * p - 1
    a = p < dt
    t = p[a] / dt[a]
    y[a] -= t + t - t * t - 1
    b = p > 1 - dt
    t = (p[b] - 1) / dt[b]
    y[b] -= t * t + t + t + 1
    return y


def square(f, f0=0.0):
    return 0.5 * (saw(f, f0) - saw(f, f0 + 0.5))


# ---------------------------------------------------------------- envelopes and notes
def note_arrays(notes):
    """notes [(start s, length s, midi, velocity 0..1)] -> frequency, gate, trigger indices (mono, retriggering)"""
    f = np.full(N, hz(notes[0][2]))
    g = np.zeros(N)
    trig = []
    for a, d, m, v in notes:
        ia, ib = int(a * FS), int((a + d) * FS)
        f[ia:] = hz(m)
        g[ia:ib] = 1
        trig.append((ia, ib, v))
    return f, g, trig


def envelope(trig, attack, decay, sustain, release):
    """ADSR (exponential), retriggered on every note"""
    e = np.zeros(N)
    last = 0.0
    for k, (ia, ib, v) in enumerate(trig):
        ic = trig[k + 1][0] if k + 1 < len(trig) else N
        n1 = ib - ia
        t = np.arange(n1) / FS
        a = np.minimum(t / attack, 1.0)
        dec = sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / decay)
        seg = np.where(t < attack, last + (1 - last) * a, dec) * v
        n2 = max(ic - ib, 0)
        t2 = np.arange(n2) / FS
        rel = (seg[-1] if n1 else 0) * np.exp(-t2 / release)
        e[ia:ib] = seg
        e[ib:ic] = rel
        last = e[ic - 1] if ic > 0 else 0
    return e


# ---------------------------------------------------------------- 4-pole tanh filter (stereo)
def filter4(xl, xr, fc, k, drive=1.5, OS=2):
    """4 one-pole stages + resonance (k ~0..3.8). The tanh at the input is the OTA input saturation. fc is an array in Hz."""
    g = (1 - np.exp(-2 * np.pi * np.minimum(fc, 16000) / (FS * OS))).tolist()
    kl = (k if np.ndim(k) else np.full(len(xl), k)).tolist()
    xl = xl.tolist()
    xr = xr.tolist()
    n = len(xl)
    yl = [0.0] * n
    yr = [0.0] * n
    a1 = a2 = a3 = a4 = b1 = b2 = b3 = b4 = 0.0
    th = math.tanh
    inv = 1 / drive
    for i in range(n):
        gi = g[i]
        ki = kl[i]
        comp = 1 + 0.5 * ki
        ul = xl[i] * comp
        ur = xr[i] * comp
        sl = sr = 0.0
        for _ in range(OS):
            a1 += gi * (th((ul - ki * a4) * drive) * inv - a1)
            a2 += gi * (a1 - a2)
            a3 += gi * (a2 - a3)
            a4 += gi * (a3 - a4)
            b1 += gi * (th((ur - ki * b4) * drive) * inv - b1)
            b2 += gi * (b1 - b2)
            b3 += gi * (b2 - b3)
            b4 += gi * (b3 - b4)
            sl += a4
            sr += b4
        yl[i] = sl / OS
        yr[i] = sr / OS
    return np.array(yl), np.array(yr)


# ---------------------------------------------------------------- effects
def delay(x, n):
    y = np.zeros_like(x)
    y[n:] = x[:len(x) - n]
    return y


def pingpong(l, r, step, feedback=0.38, count=7):
    d = int(step * FS)
    m = 0.5 * (l + r)
    ol = np.zeros(N)
    orr = np.zeros(N)
    e = m.copy()
    b, a = butter(1, 3500 / (FS / 2))
    for k in range(1, count + 1):
        e = lfilter(b, a, e) * feedback
        if k % 2:
            ol += delay(e, d * k)
        else:
            orr += delay(e, d * k)
    return ol, orr


def chorus(x, ms=12, depth=3, rate=0.35, phase=0.0):
    t = np.arange(len(x))
    d = (ms + depth * np.sin(2 * np.pi * rate * t / FS + phase)) * FS / 1000
    return np.interp(t - d, t, x, left=0)


def reverb(x, right=False):
    """Schroeder, 4 parallel combs + 2 all-pass filters, different lengths left and right"""
    combs = [1557, 1617, 1491, 1422] if not right else [1580, 1640, 1514, 1445]
    y = np.zeros_like(x)
    for L in combs:
        L = int(L * 1.6)
        xi = lfilter(*butter(1, 5000 / (FS / 2)), x)
        c = np.zeros_like(x)
        for s in range(0, len(x), L):                          # y[n] = x[n] + 0.86 y[n-L], in blocks of L
            e = min(s + L, len(x))
            c[s:e] = xi[s:e] + (0.86 * c[s - L:e - L] if s >= L else 0)
        y += c
    for L, gg in ((225, 0.7), (556, 0.7)) if not right else ((248, 0.7), (579, 0.7)):
        b = np.zeros(L + 1)
        b[0] = -gg
        b[L] = 1
        a = np.zeros(L + 1)
        a[0] = 1
        a[L] = -gg
        y = lfilter(b, a, y)
    return y * 0.12


# ---------------------------------------------------------------- parts
def arpeggio():
    notes = []
    base = np.zeros(N)
    reso = np.zeros(N)
    fmod = np.zeros(N)
    for o in range(BARS):
        root, iv = CHORDS[o % 4]
        tones = [root + 12 + x + 12 * j for j in range(3) for x in iv]       # chord notes over 3 octaves
        pattern = PATTERN_A if o < 8 else PATTERN_B
        for i, s in enumerate(pattern):
            v = 1.0 if i % 4 == 0 else 0.8
            notes.append((o * BAR + i * S16, 0.7 * S16, tones[s], v))
        # section automation, the filter opens slowly and the resonance rises
        a, b = int(o * BAR * FS), int((o + 1) * BAR * FS)
        u = o / (BARS - 1)
        base[a:b] = np.linspace(400 + 1000 * u, 400 + 1000 * (o + 1) / (BARS - 1), b - a)
        reso[a:b] = 2.2 + 1.2 * u
        fmod[a:b] = 1800 + 2500 * u
    base[b:] = base[b - 1]
    reso[b:] = reso[b - 1]
    fmod[b:] = fmod[b - 1]
    f, g, trig = note_arrays(notes)
    s0, s1, s2 = saw(f, 0.1), saw(f * 2 ** (9 / 1200), 0.4), saw(f * 2 ** (-11 / 1200), 0.7)
    fenv = envelope(trig, 0.001, 0.09, 0.0, 0.05)              # filter envelope, a fast pluck
    venv = envelope(trig, 0.002, 0.12, 0.55, 0.06)             # VCA envelope
    fc = base + fmod * fenv
    l, r = filter4(0.5 * (s0 + s1), 0.5 * (s0 + s2), fc, reso)
    return l * venv, r * venv


def bass():
    notes = []
    for o in range(4, BARS):
        root = CHORDS[o % 4][0] - 24
        for i in range(8):
            m = root + (12 if i in (3, 7) else 0)
            notes.append((o * BAR + i * 2 * S16, 1.6 * S16, m, 1.0))
    f, g, trig = note_arrays(notes)
    x = 0.6 * saw(f) + 0.5 * square(f * 0.5)                   # saw + a square one octave below (sub oscillator)
    fenv = envelope(trig, 0.001, 0.07, 0.0, 0.04)
    venv = envelope(trig, 0.002, 0.2, 0.8, 0.05)
    l, _ = filter4(x, x * 0, 180 + 900 * fenv, 1.6, drive=2.5)
    return l * venv


def pad():
    out_l = np.zeros(N)
    out_r = np.zeros(N)
    for o in range(8, BARS):
        root, iv = CHORDS[o % 4]
        a, b = int(o * BAR * FS), int((o + 1) * BAR * FS) + int(0.4 * FS)
        b = min(b, N)
        n = b - a
        tt = np.arange(n) / FS
        e = np.minimum(tt / 0.5, 1) * np.where(tt > BAR, np.exp(-(tt - BAR) / 0.15), 1)
        for x in iv + [12]:
            fr = np.full(n, hz(root + x))
            out_l[a:b] += e * (saw(fr * 2 ** (6 / 1200), RNG.random()) + saw(fr * 2 ** (-4 / 1200), RNG.random()))
            out_r[a:b] += e * (saw(fr * 2 ** (-7 / 1200), RNG.random()) + saw(fr * 2 ** (3 / 1200), RNG.random()))
    b_, a_ = butter(2, 1100 / (FS / 2))
    return chorus(lfilter(b_, a_, out_l)) * 0.06, chorus(lfilter(b_, a_, out_r), phase=1.6) * 0.06


def drums():
    kick = np.zeros(N)
    sn = np.zeros(N)
    hat = np.zeros(N)
    duck = np.ones(N)
    t = np.arange(int(0.5 * FS)) / FS
    kphase = 2 * np.pi * np.cumsum(48 + 110 * np.exp(-t / 0.03)) / FS
    k1 = np.tanh(2.2 * np.sin(kphase) * np.exp(-t / 0.16)) + 0.3 * np.exp(-t / 0.002) * RNG.standard_normal(len(t))
    ts = np.arange(int(0.4 * FS)) / FS
    nz = lfilter(*butter(2, [1200 / (FS / 2), 9000 / (FS / 2)], 'band'), RNG.standard_normal(len(ts)))
    s1 = 0.9 * nz * np.exp(-ts / 0.12) + 0.6 * np.sin(2 * np.pi * 185 * ts) * np.exp(-ts / 0.05)
    th = np.arange(int(0.08 * FS)) / FS
    h1 = lfilter(*butter(2, 7000 / (FS / 2), 'high'), RNG.standard_normal(len(th))) * np.exp(-th / 0.025)
    dz = 1 - 0.75 * np.exp(-np.arange(int(0.3 * FS)) / FS / 0.09)

    def place(dst, src, z, g=1.0):
        a = int(z * FS)
        n = min(len(src), N - a)
        dst[a:a + n] += g * src[:n]
    for o in range(4, BARS):
        for v in range(4):
            z = o * BAR + v * 4 * S16
            place(kick, k1, z)
            a = int(z * FS)
            n = min(len(dz), N - a)
            duck[a:a + n] = np.minimum(duck[a:a + n], dz[:n])
        if o >= 8:
            for v in (1, 3):
                place(sn, s1, o * BAR + v * 4 * S16)
            for i in range(16):
                if i % 2 or i in (14,):
                    place(hat, h1, o * BAR + i * S16, 0.5 if i % 4 == 3 else 0.3)
    return kick, sn, hat, duck


def save(fn, l, r):
    m = max(np.abs(l).max(), np.abs(r).max())
    l = l / m * 0.89
    r = r / m * 0.89
    w = wave.open(os.path.join(HERE, fn), 'wb')
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(FS)
    w.writeframes((np.stack([l, r], 1) * 32767).astype('<i2').tobytes())
    w.close()


if __name__ == '__main__':
    import time
    t0 = time.time()
    al, ar = arpeggio()
    print(f'arpeggio {time.time() - t0:.1f} s')
    save('dark_arpeggio.wav', al, ar)
    b = bass()
    print(f'bass {time.time() - t0:.1f} s')
    pl, pr = pad()
    k, sn, hh, duck = drums()
    print(f'pad+drums {time.time() - t0:.1f} s')
    dl, dr = pingpong(al, ar, 3 * S16)                        # dotted 8th ping-pong
    # levels set from channel rms (whole section), kick -15, arpeggio -16, bass -17, pad -20, hat -27 dB
    L = 1.0 * al + 0.5 * dl + 0.84 * b * duck + 1.4 * pl * duck + 0.33 * k + 0.26 * sn + 0.57 * hh
    R = 1.0 * ar + 0.5 * dr + 0.84 * b * duck + 1.4 * pr * duck + 0.33 * k + 0.26 * sn + 0.57 * hh
    gl = reverb(0.6 * al + 0.35 * sn + 1.4 * pl, False)
    gr = reverb(0.6 * ar + 0.35 * sn + 1.4 * pr, True)
    L, R = np.tanh(1.2 * (L + gl)), np.tanh(1.2 * (R + gr))
    save('dark_synth.wav', L, R)
    print(f'total {time.time() - t0:.1f} s, {LENGTH:.1f} s of audio')
