# Gothic chorale (my own piece, the texture is inspired by organ chorale preludes), at most 3 organ voices + textures underneath.
#   python gothic.py -> gothic.wav, gothic.png
#
# A minor, 4/4.  Three voices (trio)
#   top     chorale melody (FM organ, legato)
#   middle  flowing 8ths (analog lead model, short pluck)          -> only in drama/climax
#   bass    held roots (FM organ pedal)                             -> from the 3rd section on
# Harmony, lament bass A-G-F#-F-E-D#-E-A, drama section Dm - Bb (Neapolitan) - E7 ... D#dim7 - E.
# Peak of the drama, F# - E - D# -> E in the melody.
# Intro/outro, the "gothic four chords" of the FM texture Am F Dm E (root, fifth, upper third, upper fifth).
import os
import time
import numpy as np
from scipy.signal import lfilter, butter
from chord_textures import FS, ringmod, wind, save, HERE
from ambience import long_reverb
from analog_lead import lead

BPM = 44                           # very slow, like a Russian choral hymn
V = 60 / BPM                       # beat
BAR = 4 * V
RNG = np.random.default_rng(13)
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(n):
    return 12 * (int(n[-1]) + 1) + NOTE[n[0]] + n.count('#') - n[1:].count('b')


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# chord (bass, [3 organ notes])
CH = {'Am': (45, [57, 60, 64]), 'Em/G': (43, [55, 59, 64]), 'F#dim': (42, [54, 57, 60]), 'F': (41, [53, 57, 60]),
      'E': (40, [52, 56, 59]), 'D#dim7': (39, [54, 57, 60]), 'Dm': (50, [57, 62, 65]), 'Bb': (46, [58, 62, 65]),
      'E7': (40, [52, 56, 62])}
GOTHIC4 = [(45, [52, 60, 64]), (41, [48, 57, 60]), (50, [57, 65, 69]), (40, [47, 56, 59])]   # Am F Dm E (as in the FM texture)
PHRASE_A = ['Am', 'Em/G', 'F#dim', 'F', 'E', 'D#dim7', 'E', 'Am']
PHRASE_B = ['Dm', 'Bb', 'E7', 'Am', 'F', 'D#dim7', 'E', 'Am']
# melody, slow and stepwise like a choral hymn, narrow range (A3..C5), half and whole notes
MEL_A = [('E4', 3), ('D4', 1), ('E4', 2), ('B3', 2), ('C4', 2), ('A3', 2), ('A3', 2), ('C4', 2),
         ('B3', 4), ('C4', 2), ('A3', 2), ('B3', 2), ('G#3', 2), ('A3', 4)]
MEL_A2 = [('E4', 2), ('F4', 1), ('E4', 1), ('D4', 2), ('B3', 2), ('C4', 3), ('A3', 1), ('C4', 2), ('F4', 2),
          ('E4', 2), ('D4', 1), ('B3', 1), ('C4', 2), ('A3', 1), ('F#3', 1), ('G#3', 2), ('B3', 2), ('A3', 4)]
MEL_B = [('F4', 2), ('E4', 1), ('D4', 1), ('D4', 2), ('F4', 2), ('E4', 2), ('D4', 2), ('C4', 2), ('E4', 2),
         ('F4', 2), ('E4', 1), ('D4', 1), ('F#4', 2), ('E4', 1), ('D#4', 1), ('E4', 4), ('C4', 2), ('B3', 1), ('A3', 1)]
MEL_B2 = [('A4', 2), ('F4', 2), ('F4', 2), ('D4', 2), ('G#4', 2), ('A4', 1), ('B4', 1), ('C5', 2), ('B4', 1), ('A4', 1),
          ('A4', 2), ('F4', 1), ('E4', 1), ('F#4', 2), ('E4', 1), ('D#4', 1), ('E4', 4), ('A3', 4)]

# form (section name, chords, chords per bar, melody, bass, middle, engine, bell)
FORM = [('intro', GOTHIC4 * 2, 2, None, 0, 0, 0, 0),
        ('melody', PHRASE_A, 1, MEL_A, 0, 0, 0, 0),
        ('bass', PHRASE_A, 1, MEL_A2, 1, 0, 0, 0),
        ('drama', PHRASE_B, 1, MEL_B, 1, 1, 1, 0),
        ('climax', PHRASE_B, 1, MEL_B2, 1, 1, 1, 1),
        ('outro', GOTHIC4 + [(45, [52, 57, 64])], 2, None, 0, 0, 0, 0)]     # last one is an open fifth on A (no third)


def time_chart():
    t = 0.0
    chords = []
    mel = []
    bass = []
    middle = []
    sections = []
    bell = []
    engine = []
    for name, chs, k, m, b, o, mo, c in FORM:
        d = BAR / k
        sections.append((name, t))
        for i, a in enumerate(chs):
            ba, tones = CH[a] if isinstance(a, str) else a
            last = name == 'outro' and i == len(chs) - 1
            dd = 4 * BAR if last else d
            chords.append((t, dd, ba, tones))
            if b:   # like a choir bass, the root held through the chord (doubled at the octave)
                bass.append((t, dd, ba + 12))
                bass.append((t, dd, ba))
            if o:   # middle voice, chord notes up and down
                tones4 = sorted(tones) + [sorted(tones)[1] + 12]
                for j in range(8):                     # 8ths (heavier)
                    middle.append((t + j * V / 2, 0.4 * V, tones4[[0, 1, 2, 3, 2, 1, 2, 1][j]]))
            if c and i % 2 == 0:
                bell.append(t)
            if mo:
                engine.append((t, dd))
            t += dd
        if m:
            z = sections[-1][1]
            elapsed = 0.0
            strength = dict(melody=0.7, bass=0.8, drama=0.95, climax=1.0).get(name, 0.8)
            for n, v in m:
                arc = 0.65 + 0.35 * np.sin(np.pi * ((elapsed % 16) + v / 2) / 16)      # phrase arc over 4 bars
                mel.append((z, v * V, midi(n), strength * arc))
                z += v * V
                elapsed += v
    return chords, mel, bass, middle, bell, engine, sections, t


CHORDS, MEL, BASS, MIDDLE, BELL, ENGINE, SECTIONS, END = time_chart()
TAIL = 22.0                        # so the bowl ringing and the reverb are not cut at the end
T = END + TAIL
N = int(T * FS)


# ---------------------------------------------------------------- FM organ (one segment per note)
def fm_notes(notes, ind0=1.0, x=0.06, ratio=1.414, det_c=4.0):
    """[(t0, length, midi)] -> stereo FM organ. Window edge x s (legato overlap). The right channel is det_c cent off."""
    l = np.zeros(N)
    r = np.zeros(N)
    for nt in notes:
        t0, d, m = nt[:3]
        vel = nt[3] if len(nt) > 3 else 1.0
        a = max(int((t0 - x) * FS), 0)
        b = min(int((t0 + d + x) * FS), N)
        tt = np.arange(a, b) / FS
        w = np.sin(np.pi / 2 * np.clip(np.minimum((tt - (t0 - x)) / (2 * x), ((t0 + d + x) - tt) / (2 * x)), 0, 1)) ** 2
        w *= vel * (0.75 + 0.25 * np.exp(-np.maximum(tt - t0, 0) / 2.5))        # long notes fade a little
        ind = ind0 * (1 + 0.35 * np.sin(2 * np.pi * tt / 11.0))
        for chan, det in ((l, 1.0), (r, 2 ** (det_c / 1200))):
            f = hz(m) * det
            chan[a:b] += w * np.sin(2 * np.pi * f * tt + ind * np.sin(2 * np.pi * f * ratio * tt))
    return l, r


def organ_chords():
    """intro/outro, the gothic four chords (bass + 3 notes), long window"""
    notes = []
    for t0, d, ba, tones in CHORDS:
        if not any(t0 >= z for name, z in SECTIONS if name == 'outro') and t0 >= SECTIONS[1][1]:
            continue
        for m in [ba] + tones:
            notes.append((t0, d, m))
    last_t = max(t0 for t0, d, m in notes)
    l, r = fm_notes([nt for nt in notes if nt[0] < last_t], ind0=1.2, x=0.6, det_c=2.5)
    # last chord (open fifth on A), released slowly over 3 s
    l2, r2 = fm_notes([nt for nt in notes if nt[0] == last_t], ind0=1.2, x=3.0, det_c=2.5)
    return l + l2, r + r2


def fm_under():
    """the FM metal chords of the intro/outro go on quietly underneath from melody to climax.
    No bass (the FM organ bass already has it), index 0.5 (so the 1.414 sidebands stay weak and nothing sounds out of tune),
    long crossfade, 1.5 kHz low-pass. It merges with the intro/outro organ chords over 8 s."""
    t1 = SECTIONS[1][1]
    t2 = [z for name, z in SECTIONS if name == 'outro'][0]
    notes = [(t0, d, m) for t0, d, ba, tones in CHORDS if t1 - 4 <= t0 < t2 + 2 for m in tones]
    l, r = fm_notes(notes, ind0=0.5, x=1.0, det_c=2.5)
    t = np.arange(N) / FS
    g = np.clip((t - (t1 - 6)) / 8.0, 0, 1) * np.clip((t2 + 6 - t) / 8.0, 0, 1)
    dyn = dict(intro=0.35, melody=0.35, bass=0.55, drama=0.75, climax=0.75, outro=0.7)    # "behind the door" under the melody
    g *= np.interp(t, [z + 4 for name, z in SECTIONS], [dyn[name] for name, z in SECTIONS])
    b, a = butter(2, 1500 / (FS / 2))                                                 # from far away, no highs
    l, r = lfilter(b, a, l * g), lfilter(b, a, r * g)
    yl, yr = cathedral_reverb(l), cathedral_reverb(r, True)
    k = np.sqrt(np.mean(l ** 2) / np.mean(yl ** 2))
    return 0.3 * l + k * yl, 0.3 * r + k * yr                                         # mostly reverb, from the next room


def death_bell():
    """heavy bell, FM 1 to 1.4 (inharmonic), low A, 7 s decay, every 2 bars in the climax"""
    l = np.zeros(N)
    r = np.zeros(N)
    k = int(9 * FS)
    tt = np.arange(k) / FS
    for t0 in BELL:
        f = hz(45)
        y = np.sin(2 * np.pi * f * tt + (0.6 + 1.6 * np.exp(-tt / 1.5)) * np.sin(2 * np.pi * 1.4 * f * tt))
        y += 0.4 * np.sin(2 * np.pi * 2.76 * f * tt) * np.exp(-tt / 2.0)
        y *= np.exp(-tt / 3.5) * np.minimum(tt / 0.008, 1)
        a = int(t0 * FS)
        b = min(a + k, N)
        l[a:b] += y[:b - a]
        r[a:b] += y[:b - a]
    return lfilter(*butter(2, 2500 / (FS / 2)), l), lfilter(*butter(2, 2500 / (FS / 2)), r)


def middle_voice():
    """analog lead model, a short pluck (filtered branch, little resonance, short envelope). Only the needed span is computed."""
    if not MIDDLE:
        return np.zeros(N), np.zeros(N)
    a0 = MIDDLE[0][0] - 0.1
    a1 = MIDDLE[-1][0] + 1.0
    n = int((a1 - a0) * FS)
    gate = np.zeros(n)
    f = np.full(n, hz(MIDDLE[0][2]))
    for t0, d, m in MIDDLE:
        i = int((t0 - a0) * FS)
        e = int((t0 - a0 + d) * FS)
        f[i:] = hz(m)
        gate[i:e] = 1
    x = lead(gate, f, FS, LMIX=1.0, RESO=0.35, DECAY=0.15)['line']
    x = lfilter(*butter(1, 20 / (FS / 2), 'high'), x)
    l = np.zeros(N)
    r = np.zeros(N)
    i = int(a0 * FS)
    l[i:i + n] = 0.8 * x
    r[i:i + n] = 1.0 * x          # slightly to the right
    return l, r


def engine():
    cz = [(t0, d, [ba] + tones) for t0, d, ba, tones in CHORDS]
    l, r = ringmod(cz, N)
    t = np.arange(N) / FS
    g = np.zeros(N)
    for t0, d in ENGINE:
        a, b = int(t0 * FS), int((t0 + d) * FS)
        g[a:b] = 1
    g = lfilter([1 - np.exp(-1 / (1.5 * FS))], [1, -np.exp(-1 / (1.5 * FS))], g)          # slow fade in/out
    pulse = 0.3 + 0.7 * (0.5 + 0.5 * np.cos(2 * np.pi * t / (2 * V))) ** 3                  # half-note pulse
    return l * g * pulse, r * g * pulse


def bowl_notes():
    """one bow stroke per chord. The note comes from the chord (E2..E3), a note shared with the previous two bowls,
    a fourth or a fifth is preferred, half and whole steps (they beat when they overlap) are avoided."""
    out = []
    prev = [45]
    for a, d, ba, tones in CHORDS:
        candidates = {40 + (p - 40) % 12 for p in [ba] + tones}         # chord notes, E2..D#3

        def cost(c):
            m = 0.0
            for j, o in enumerate(prev[-2:][::-1]):
                i = abs(c - o) % 12
                i = min(i, 12 - i)
                # repeating a note is static (2), thirds/fourths/fifths flow, half/whole steps beat (12), the tritone is harsh (5)
                m += (12 if i in (1, 2) else {0: 2.0, 3: 0.8, 4: 0.8, 5: 1.0, 6: 5}.get(i, 3)) * (1 if j == 0 else 0.6)
            return m - (1.0 if c % 12 == ba % 12 else 0)
        k = min(sorted(candidates), key=cost)
        out.append((a, d, k))
        prev.append(k)
    return out


BOWL_MODES = [(1.0, 1.0, 1.0), (2.0, 0.2, 0.9), (3.0, 0.35, 0.85), (5.02, 0.15, 0.8), (8.03, 0.06, 0.7), (12.0, 0.03, 0.6)]   # tuned to the harmonics


def bowl_pedal():
    """bowed bowl, swells on every chord (1.2 s), the energy drops slowly while held (ghostly), rings for 6 s.
    Little dry sound, a lot of its own long reverb. Level follows the section, 10 s fade in."""
    from scipy.signal import lfilter as lf
    n = N
    t = np.arange(n) / FS
    out = [np.zeros(n), np.zeros(n)]
    notes = bowl_notes()
    for chan in (0, 1):
        for k in sorted({k for a, d, k in notes}):
            bow = np.zeros(n)
            for a, d, kk in notes:
                if kk != k:
                    continue
                i = int(a * FS)
                j = min(int((a + d + 1.5) * FS), n)
                tt = t[i:j] - a
                env = np.sin(np.pi / 2 * np.clip(tt / 1.2, 0, 1)) ** 2 * np.exp(-np.maximum(tt - 1.2, 0) / 2.2)
                env *= np.clip((a + d + 1.5 - t[i:j]) / 1.5, 0, 1)                # the bow lifts (the ringing goes on)
                bow[i:j] += env
            bow *= RNG.standard_normal(n)
            f0 = hz(k) * (2 ** (2.0 / 1200) if chan else 1.0)
            for ratio, gain, tk in BOWL_MODES:
                f = f0 * ratio
                w = 2 * np.pi * f / FS
                rr = np.exp(-1 / (6.0 * tk * FS))
                out[chan] += gain * (1 - rr) * 2 * np.sin(w) * lf([1], [1, -2 * rr * np.cos(w), rr * rr], bow)
    l, r = out
    dyn = dict(intro=0.5, melody=0.35, bass=0.6, drama=1.0, climax=1.0, outro=0.75)
    z = [b for a, b in SECTIONS]
    g = np.interp(t, [b + 3 for b in z] + [T], [dyn[a] for a, b in SECTIONS] + [0.75]) * np.clip(t / 10.0, 0, 1) ** 2
    l, r = l * g, r * g
    yl, yr = long_reverb(l, feedback=0.94), long_reverb(r, True, feedback=0.94)
    k = np.sqrt(np.mean(l ** 2) / np.mean(yl ** 2))
    return 0.35 * l + 1.0 * k * yl, 0.35 * r + 1.0 * k * yr


def bowl_melody(notes=None):
    """melody = bowed bowl (the same modes as texture_bowls_chords, 2.5 s ring). Every note gets a bow stroke,
    when the next note starts the previous one dies in 0.7 s (so seconds in a stepwise melody do not beat)."""
    from scipy.signal import lfilter as lf
    # bowl tuned to the harmonics (the old 2.71 mode sat 176 cent below the 3rd harmonic and clashed by a semitone)
    modes = [(1.0, 1.0, 1.0), (2.0, 0.25, 0.8), (3.0, 0.4, 0.72), (5.02, 0.2, 0.48), (8.03, 0.1, 0.32), (12.0, 0.05, 0.2)]
    l = np.zeros(N)
    r = np.zeros(N)
    for t0, d, m, vel in (notes or MEL):
        a = int(t0 * FS)
        b = min(int((t0 + d + 4.0) * FS), N)
        tt = np.arange(b - a) / FS
        x_in = min(0.6, 0.35 * d)
        bow = np.sin(np.pi / 2 * np.clip(tt / x_in, 0, 1)) ** 2 * np.clip((d + 0.3 - tt) / 0.4, 0, 1)
        decay = np.where(tt < d, 1.0, np.exp(-(tt - d) / 0.7))
        for chan, det in ((l, 1.0), (r, 2 ** (3 / 1200))):
            x = bow * RNG.standard_normal(len(tt))
            y = np.zeros(len(tt))
            f0 = hz(m) * det
            for ratio, gain, tk in modes:
                f = f0 * ratio
                if f > FS / 2.2:
                    continue
                w = 2 * np.pi * f / FS
                rr = np.exp(-1 / (2.5 * tk * FS))
                y += gain * (1 - rr) * 2 * np.sin(w) * lf([1], [1, -2 * rr * np.cos(w), rr * rr], x)
            chan[a:b] += vel * y * decay
    return l, r


def alto_notes():
    """choir alto, under every melody note, the chord note 3..9 semitones below (small steps preferred)"""
    out = []
    prev = None
    for t0, d, m, vel in MEL:
        ch = next(((ba, tones) for a, dd, ba, tones in CHORDS if a <= t0 + 1e-6 < a + dd), CHORDS[-1][2:])
        pcs = {p % 12 for p in [ch[0]] + list(ch[1])}
        cand = [c for c in range(m - 9, m - 2) if c % 12 in pcs] or [m - 5]
        c = min(cand, key=lambda c: (abs(c - prev) if prev else 0) + 0.3 * abs((m - c) - 4))
        out.append((t0, d, c, vel))
        prev = c
    return out


def cathedral_reverb(x, right=False, rt=9.0):
    """church acoustics, 60 ms pre-delay + early reflections + 8 combs (RT60 = rt s) + 4 all-pass, damped highs"""
    from scipy.signal import lfilter as lf
    d0 = int(0.06 * FS)
    x = np.concatenate([np.zeros(d0), x])[:len(x)]
    x = lf(*butter(1, 2500 / (FS / 2)), x)
    er = x.copy()
    for ms, g in ((17, 0.5), (29, 0.4), (41, 0.35), (58, 0.3), (73, 0.25), (91, 0.2)):
        k = int(ms * FS / 1000) + (7 if right else 0)
        er[k:] += g * x[:-k]
    y = np.zeros_like(x)
    for L in ((2909, 3209, 3511, 3803, 4091, 4397, 4703, 5011) if not right else (2953, 3251, 3557, 3851, 4133, 4441, 4751, 5059)):
        g = 10 ** (-3 * L / (rt * FS))
        c = np.zeros_like(x)
        for s0 in range(0, len(x), L):
            e = min(s0 + L, len(x))
            c[s0:e] = er[s0:e] + (g * c[s0 - L:e - L] if s0 >= L else 0)
        y += c
    for L, g in ((347, 0.7), (113, 0.7), (37, 0.7), (601, 0.6)) if not right else ((359, 0.7), (127, 0.7), (41, 0.7), (617, 0.6)):
        b = np.zeros(L + 1)
        b[0] = -g
        b[L] = 1
        a = np.zeros(L + 1)
        a[0] = 1
        a[L] = -g
        y = lf(b, a, y)
    return lf(*butter(1, 3500 / (FS / 2)), y)


def moving_wind():
    """light pitched wind, follows the chord notes and the section dynamics, wanders slowly left and right"""
    cz = [(a, d, [ba] + tones) for a, d, ba, tones in CHORDS]
    l, r = wind(cz, N, narrow=3.0, wide=0.35)
    dyn = dict(intro=0.8, melody=0.45, bass=0.6, drama=1.0, climax=1.0, outro=0.7)
    z = [b for a, b in SECTIONS] + [T]
    g = np.interp(np.arange(N) / FS, [b + 2 for b in z[:-1]] + [T], [dyn[a] for a, b in SECTIONS] + [0.3])
    t = np.arange(N) / FS
    p = 0.3 * np.sin(2 * np.pi * t / 20.0)
    return l * g * (1 + p), r * g * (1 - p)


def norm(l, r, mode):
    if mode == 'peak':
        m = max(np.abs(l).max(), np.abs(r).max()) + 1e-12
        return l / m * 3, r / m * 3
    s = np.sqrt(0.5 * (l.std() ** 2 + r.std() ** 2)) + 1e-12
    return l / s, r / s


if __name__ == '__main__':
    t0 = time.time()
    print('sections', ', '.join(f'{a} {z:.0f} s' for a, z in SECTIONS), f'| end {END:.0f} s')
    LAYERS = [  # (name, generator, normalisation, level dB, reverb send), levels set from per-section measurements
        ('wind', moving_wind, 'rms', -27, 0.25),
        # bowl, legato, a long pedal-like ring of 6 s, 2 cent detune, 5 dB down
        ('bowls', bowl_pedal, 'rms', -30, 0.3),
        ('organ', organ_chords, 'rms', -15, 0.45),
        ('fm under', fm_under, 'rms', -42, 0.3),
        ('melody', bowl_melody, 'rms', -18, 0.5),
        ('bass', lambda: fm_notes(BASS, ind0=0.8, x=0.5, ratio=1.0, det_c=2.0), 'rms', -22, 0.5),
        ('alto', lambda: bowl_melody(alto_notes()), 'rms', -24, 0.6),
        ('middle', middle_voice, 'peak', -25, 0.5),
        ('engine', engine, 'rms', -28, 0.3),
        ('bell', death_bell, 'peak', -20, 0.8)]
    L = np.zeros(N)
    R = np.zeros(N)
    SL = np.zeros(N)
    SR = np.zeros(N)
    layer = {}
    for name, f, nm, db, send in LAYERS:
        l, r = norm(*f(), nm)
        g = 10 ** (db / 20)
        l, r = l * g, r * g
        layer[name] = (l, r)
        L += l
        R += r
        SL += l * send
        SR += r * send
        print(f'{name:9s} {time.time() - t0:.1f} s', flush=True)
    yl = cathedral_reverb(SL)
    yr = cathedral_reverb(SR, True)
    k = np.sqrt(np.mean(SL ** 2) / np.mean(yl ** 2))
    L = np.tanh(1.1 * (0.8 * L + 1.1 * k * yl))     # church acoustics, the reverb dominates
    R = np.tanh(1.1 * (0.8 * R + 1.1 * k * yr))
    fade = np.clip((T - np.arange(N) / FS) / 8.0, 0, 1) ** 1.5           # last 8 s, the pedal is released slowly
    L, R = L * fade, R * fade
    m = max(np.abs(L).max(), np.abs(R).max())
    L, R = L / m * 0.89, R / m * 0.89
    save('gothic.wav', L, R)
    print(f'gothic.wav {T:.0f} s of audio, {time.time() - t0:.1f} s to compute')
    bounds = [z for a, z in SECTIONS] + [END]
    for (name, a), b in zip(SECTIONS, bounds[1:]):
        s = slice(int(a * FS), int(b * FS))
        top = np.sqrt(np.mean(L[s] ** 2 + R[s] ** 2) / 2) * m / 0.89
        print(f'{name:7s}', ' '.join(f'{k_} {20 * np.log10(np.sqrt(np.mean(x[0][s] ** 2)) / top + 1e-9):.0f}' for k_, x in layer.items()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.specgram(0.5 * (L + R), NFFT=4096, Fs=FS, noverlap=3072, cmap='magma', vmin=-120)
    ax.set_yscale('symlog', linthresh=200)
    ax.set_ylim(40, 12000)
    for name, z in SECTIONS:
        ax.axvline(z, color='w', lw=0.6)
        ax.text(z + 0.8, 7000, name, color='w', fontsize=8)
    ax.set_xlabel('s')
    ax.set_ylabel('Hz')
    ax.set_title('gothic.wav  (A minor, 44 BPM, at most 3 organ voices)')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'gothic.png'), dpi=100)
