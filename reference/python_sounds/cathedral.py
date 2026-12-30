# "Cathedral", the textures used as instruments + a melody played by the digital twin of the analog lead.
#   python cathedral.py -> cathedral.wav, cathedral.png
#
# A minor, 70 BPM, every chord lasts 2 bars (8 beats = 6.86 s).
#   A intro   Am F C G     wind + bowl set
#   B theme   Am F C G     + FM organ, the melody comes in
#   C dark    Dm Am F E    harmonic minor (the G# of E), the ring-mod "engine" pulses with the beat
#   D climax  Am F C G     everything, the melody climbs, sparse bells
#   E outro   F G Am Am    thinning out, ends on a long Am
import os
import time
import numpy as np
from chord_textures import FS, fm_drone, bowl_set, ringmod, wind, bells, save, HERE
from ambience import long_reverb
from analog_lead import lead

BPM = 70
BEAT = 60 / BPM
CHORD_LEN = 8 * BEAT
TONES = dict(Am=[45, 52, 60, 64, 69], F=[41, 48, 57, 60, 65], C=[48, 55, 60, 64, 67], G=[43, 50, 59, 62, 67],
             Dm=[50, 57, 62, 65, 69], E=[40, 47, 56, 59, 64])          # [root (bowl/engine), organ notes...]
FORM = ['Am', 'F', 'C', 'G',  'Am', 'F', 'C', 'G',  'Dm', 'Am', 'F', 'E',  'Am', 'F', 'C', 'G',  'F', 'G', 'Am', 'Am']
SECTION = {k: i * 4 * CHORD_LEN for i, k in enumerate('ABCDE')}
TAIL = 9.0
T = len(FORM) * CHORD_LEN + TAIL
N = int(T * FS)
CHART = [(i * CHORD_LEN, CHORD_LEN, TONES[a]) for i, a in enumerate(FORM)]

# melody (note, beats), '-' = rest. 8 beats per chord.
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(n):
    if n == '-':
        return None
    return 12 * (int(n[-1]) + 1) + NOTE[n[0]] + n.count('#')


MELODY = {
    'B': [('E5', 2), ('D5', 1), ('C5', 1), ('B4', 2), ('C5', 2),          # Am
          ('A4', 3), ('C5', 1), ('F5', 2), ('E5', 2),                     # F
          ('G4', 2), ('C5', 1), ('E5', 1), ('G5', 3), ('F5', 1),          # C
          ('E5', 2), ('D5', 2), ('B4', 2), ('D5', 2)],                    # G
    'C': [('F5', 2), ('E5', 1), ('D5', 1), ('A4', 4),                     # Dm
          ('C5', 2), ('B4', 1), ('A4', 1), ('E5', 4),                     # Am
          ('F5', 2), ('E5', 1), ('D5', 1), ('C5', 2), ('B4', 2),          # F
          ('G#4', 4), ('B4', 2), ('E5', 2)],                              # E  (G# = harmonic minor tension)
    'D': [('A5', 2), ('G5', 1), ('E5', 1), ('C5', 2), ('E5', 2),          # Am
          ('F5', 3), ('E5', 1), ('C5', 2), ('A4', 2),                     # F
          ('G5', 2), ('E5', 1), ('G5', 1), ('C6', 3), ('B5', 1),          # C
          ('A5', 2), ('G5', 2), ('D5', 2), ('B4', 2)],                    # G
    'E': [('A5', 8), ('G5', 4), ('D5', 4), ('E5', 8), ('A4', 8)],          # F G Am Am
}


def melody_signal():
    """note list -> gate + frequency (delayed vibrato, 5 Hz after 0.35 s, +-9 cent)"""
    gate = np.zeros(N)
    f = np.full(N, 440.0)
    t = np.arange(N) / FS
    vib = np.zeros(N)
    for b in 'BCDE':
        z = SECTION[b]
        for n, v in MELODY[b]:
            m = midi(n)
            d = v * BEAT
            if m is not None:
                a, e = int(z * FS), int((z + d - 0.06) * FS)
                f[a:] = 440 * 2 ** ((m - 69) / 12)
                gate[a:e] = 1
                tt = np.arange(e - a) / FS
                vib[a:e] = np.clip((tt - 0.35) / 0.4, 0, 1)
            z += d
    return gate, f * 2 ** (9 / 1200 * vib * np.sin(2 * np.pi * 5 * t))


def curve(points):
    t = np.arange(N) / FS
    z, g = zip(*points)
    return np.interp(t, z, g) ** 2


def rms1(l, r):
    s = np.sqrt(0.5 * (l.std() ** 2 + r.std() ** 2))
    return l / s, r / s


if __name__ == '__main__':
    t0 = time.time()
    A, B, C, D, E = (SECTION[k] for k in 'ABCDE')

    def engine():
        l, r = ringmod(CHART, N)
        t = np.arange(N) / FS
        pulse = (0.25 + 0.75 * (0.5 + 0.5 * np.cos(2 * np.pi * t / BEAT)) ** 3)      # an engine that pulses with the beat
        return l * pulse, r * pulse

    def melody():
        g, f = melody_signal()
        x = lead(g, f, FS, LMIX=0.75, RESO=0.5, DECAY=0.55)['line']
        from scipy.signal import butter, lfilter
        x = lfilter(*butter(1, 20 / (FS / 2), 'high'), x)          # output capacitor, removes DC (no drift in the rests)
        # mono melody, the right channel is delayed 9 ms for a little width
        d = int(0.009 * FS)
        return x, np.concatenate([np.zeros(d), x[:-d]])
    # (name, generator, level dB, curve, reverb send)
    LAYERS = [
        ('wind', lambda: wind(CHART, N), -19, [(0, 0), (8, 1), (B + 5, 0.7), (D, 0.5), (E, 0.8), (T - 3, 0.5), (T, 0)], 0.2),
        ('bowls', lambda: bowl_set(CHART, N, 3.5), -13, [(0, 0), (4, 1), (E + 2 * CHORD_LEN, 1), (T, 0)], 0.5),
        ('organ', lambda: fm_drone(CHART, N), -15, [(0, 0), (B - 4, 0), (B + 4, 0.9), (C, 0.8), (D, 1), (E + 3 * CHORD_LEN, 0.7), (T - 2, 0)], 0.4),
        ('engine', engine, -19, [(0, 0), (C - 2, 0), (C + 3, 1), (D - 3, 1), (D + 2, 0.3), (E, 0), (T, 0)], 0.3),
        ('melody', melody, -13, [(0, 1), (T, 1)], 0.45),
        ('bells', lambda: bells(CHART, N, D, E + 2 * CHORD_LEN, 9.0), -17, [(0, 1), (T, 1)], 0.9),
    ]
    L = np.zeros(N)
    R = np.zeros(N)
    SL = np.zeros(N)
    SR = np.zeros(N)
    layer = {}
    for name, f, db, pts, send in LAYERS:
        l, r = f()
        if name in ('bells', 'melody'):      # sparse / single voice, normalised to the peak
            m = max(np.abs(l).max(), np.abs(r).max())
            l, r = l / m * 3, r / m * 3
        else:
            l, r = rms1(l, r)
        g = curve(pts) * 10 ** (db / 20)
        layer[name] = (l * g, r * g)
        L += l * g
        R += r * g
        SL += l * g * send
        SR += r * g * send
        print(f'{name:7s} {time.time() - t0:.1f} s', flush=True)
    yl = long_reverb(SL)
    yr = long_reverb(SR, True)
    k = np.sqrt(np.mean(SL ** 2) / np.mean(yl ** 2))
    L = np.tanh(1.1 * (L + 0.8 * k * yl))
    R = np.tanh(1.1 * (R + 0.8 * k * yr))
    m = max(np.abs(L).max(), np.abs(R).max())
    L, R = L / m * 0.89, R / m * 0.89
    save('cathedral.wav', L, R)
    print(f'cathedral.wav {T:.0f} s of audio, {time.time() - t0:.1f} s to compute')
    # layer levels per section (dB, relative to the mix)
    for b, (a, z) in zip('ABCDE', [(A, B), (B, C), (C, D), (D, E), (E, T)]):
        s = slice(int(a * FS), int(z * FS))
        top = np.sqrt(np.mean(L[s] ** 2 + R[s] ** 2) / 2) * m / 0.89
        print(b, ' '.join(f'{name} {20 * np.log10(np.sqrt(np.mean(x[0][s] ** 2)) / top + 1e-9):.0f}' for name, x in layer.items()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.specgram(0.5 * (L + R), NFFT=4096, Fs=FS, noverlap=3072, cmap='magma', vmin=-120)
    ax.set_yscale('symlog', linthresh=200)
    ax.set_ylim(40, 12000)
    for b, s in zip('ABCDE', ('A intro', 'B theme (organ + melody)', 'C dark (Dm Am F E, engine)', 'D climax (+bells)', 'E outro')):
        ax.axvline(SECTION[b], color='w', lw=0.6)
        ax.text(SECTION[b] + 0.8, 7000, s, color='w', fontsize=8)
    ax.set_xlabel('s')
    ax.set_ylabel('Hz')
    ax.set_title('cathedral.wav  (A minor, 70 BPM)')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'cathedral.png'), dpi=100)
