# Requiem fughetta, 4 independent voices (S A T B), imitative entries, no ostinato.  python requiem.py
#   -> requiem.wav, requiem.png, requiem_notes.txt
#
# A minor, 44 BPM, 4/4. Subject (4 bars)  A-C-B | E-D-C | B-A-G# | A
#   entries  tenor (subject) -> alto (answer a fifth up, E-G-F# | B-A-G | F#-E-D# | E)
#            -> soprano (subject, an octave up) -> bass (subject, an octave down)
#   the voices that do not carry the subject are free voices found by a counterpoint search (write_voice below).
#   frame, the FM "gothic four chords" (Am F Dm E) at the start and the end.
import os
import time
import numpy as np
from scipy.signal import lfilter, butter
from chord_textures import FS, wind, save, HERE
from gothic import fm_notes, cathedral_reverb

BPM = 44
V = 60 / BPM
BAR = 4 * V
RNG = np.random.default_rng(29)
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(n):
    return 12 * (int(n[-1]) + 1) + NOTE[n[0]] + n.count('#') - n[1:].count('b')


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']


def name(m):
    return f'{NAMES[m % 12]}{m // 12 - 1}'


# chords, pitch classes + notes forbidden in that bar (no cross relations)
CHORD = {'Am': ({9, 0, 4}, set()), 'C': ({0, 4, 7}, set()), 'E': ({4, 8, 11}, {7}), 'E7': ({4, 8, 11, 2}, {7}),
         'Em': ({4, 7, 11}, set()), 'B': ({11, 3, 6}, {2, 5}), 'Dm': ({2, 5, 9}, set()), 'Bb': ({10, 2, 5}, {11}),
         'F': ({5, 9, 0}, set()), 'D#dim7': ({3, 6, 9, 0}, {2, 5}), 'Am/E': ({9, 0, 4}, set())}
ROOT = {'Am': 9, 'C': 0, 'E': 4, 'E7': 4, 'Em': 4, 'B': 11, 'Dm': 2, 'Bb': 10, 'F': 5, 'D#dim7': 3, 'Am/E': 4}
SCALE = {9, 11, 0, 2, 4, 5, 7}                                          # A natural minor
RANGE = dict(S=(60, 76), A=(55, 71), T=(48, 64), B=(40, 55))
ORDER = ['S', 'A', 'T', 'B']

SUBJECT = [('A', 2), ('C', 1), ('B', 1), ('E', 2), ('D', 1), ('C', 1), ('B', 2), ('A', 1), ('G#', 1), ('A', 4)]
SUBJECT_OCT = [0, 1, 0, 1, 1, 1, 0, 0, 0, 0]                              # A3 C4 B3 E4 D4 C4 B3 A3 G#3 A3 (base octave 3)
ANSWER = [('E', 2), ('G', 1), ('F#', 1), ('B', 2), ('A', 1), ('G', 1), ('F#', 2), ('E', 1), ('D#', 1), ('E', 4)]
ANSWER_OCT = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]                               # E4 G4 F#4 B4 A4 G4 F#4 E4 D#4 E4


def subject(octave, answer=False):
    t, o = (ANSWER, ANSWER_OCT) if answer else (SUBJECT, SUBJECT_OCT)
    return [(midi(f'{n}{octave + k}'), v) for (n, v), k in zip(t, o)]


# plan (bar count, chords, {voice: fixed note list}, free voices)
DRAMA_S = [(midi(n), v) for n, v in [('F4', 2), ('E4', 1), ('D4', 1), ('F4', 2), ('D4', 2), ('E4', 2), ('G#4', 2), ('A4', 2), ('E4', 2),
                                     ('A4', 2), ('G4', 1), ('F4', 1), ('F#4', 2), ('E4', 1), ('D#4', 1), ('E4', 4), ('E4', 2), ('C4', 2)]]
PLAN = [
    ('tenor subject', ['Am', 'Am', 'E', 'Am'], {'T': subject(3)}, []),
    ('alto answer', ['Em', 'Em', 'B', 'Em'], {'A': subject(4, True)}, ['T']),
    ('soprano subject', ['Am', 'Am', 'E', 'Am'], {'S': subject(4)}, ['A', 'T']),
    ('bass subject', ['Am', 'C', 'E', 'Am'], {'B': subject(2)}, ['S', 'A', 'T']),
    ('drama', ['Dm', 'Bb', 'E7', 'Am', 'F', 'D#dim7', 'E', 'Am'], {'S': DRAMA_S}, ['A', 'T', 'B']),
    ('final entry', ['Am', 'Am', 'E', 'Am'], {'S': subject(4)}, ['A', 'T', 'B']),
]
RHYTHMS = [(2, 2), (2, 1, 1), (1, 1, 2), (3, 1), (1, 2, 1)]


def write_voice(voice, start_bar, chords, fixed, long_last_bar):
    """counterpoint search (beam width 200). fixed is {voice: [(start beat, length, note)]} (voices already written)."""
    lo, hi = RANGE[voice]
    # rhythm, for every bar a pattern different from the rhythm of the other voices in the same bar
    events = []
    for k, ch in enumerate(chords):
        z0 = (start_bar + k) * 4
        others = {tuple(round(d, 3) for b, d, m in v if z0 <= b < z0 + 4) for v in fixed.values()}
        if long_last_bar and k == len(chords) - 1:
            pat = (4,) if voice == 'B' else (2, 2)    # upper voices can resolve a suspension on the last chord
        else:
            choice = [r for r in RHYTHMS if r not in others] or RHYTHMS
            pat = choice[RNG.integers(len(choice))]
        z = z0
        for d in pat:
            events.append((z, d, ch))
            z += d

    def sounding(v, z):
        for b, d, m in fixed[v]:
            if b <= z < b + d:
                return m
        return None

    def onsets(z, d):
        s = {z}
        for v in fixed.values():
            for b, dd, m in v:
                if z < b < z + d:
                    s.add(b)
        return sorted(s)
    beam = [(0.0, [], [])]
    last_z = events[-1][0]
    cadence_z = last_z - 8                                           # last two bars, cadence
    for e, (z, d, ch) in enumerate(events):
        pcs, forbidden = CHORD[ch]
        allowed = (SCALE | pcs) - forbidden
        strong = (z % 4) in (0, 2)
        change = e > 0 and z % 4 == 0 and events[e - 1][2] != ch      # strong beat where the chord changes
        cadence = z >= cadence_z
        prev_ch = events[e - 1][2] if e else ch
        new = []
        for cost, path, sus in beam:
            q = path[-1] if path else None
            for p in range(lo, hi + 1):
                if p % 12 not in allowed:
                    continue
                c = cost
                # SUSPENSION, the previous note is held (tied) through the chord change, clashes with the new chord, then resolves down by step
                suspension = (e < len(events) - 1 and voice != 'B' and change and q == p and p % 12 not in pcs
                              and p % 12 in CHORD[prev_ch][0] and not (sus and sus[-1]))
                if sus and sus[-1]:                                     # the previous note was a suspension, it must resolve now
                    if not (q - p in (1, 2) and p % 12 in pcs):
                        c += 40
                if q is not None and q % 12 == 8 and ch in ('Am', 'Am/E') and p % 12 != 9:
                    c += 15                                             # leading tone (G#) to A
                if q is not None and q % 12 == 3 and ch == 'Em' and p % 12 != 4:
                    c += 15                                             # D# to E
                if q is not None:
                    i = abs(p - q)
                    c += {0: 0 if suspension else 3, 1: 0, 2: 0, 3: 1, 4: 1.2, 5: 2, 7: 2.5, 8: 5, 9: 5, 12: 4}.get(i, 25)
                    if i == 6:
                        c += 25
                    if len(path) > 1 and abs(q - path[-2]) > 4 and (p - q) * (q - path[-2]) > 0:
                        c += 6                                          # turn back after a leap
                else:
                    c += 0.15 * abs(p - (lo + hi) / 2)
                if suspension:
                    c += -5 if cadence else 1.5                         # encouraged in the cadence, rare elsewhere
                elif strong and p % 12 not in pcs:
                    c += 9
                if cadence and z == last_z and q is not None and abs(p - q) > 2:
                    c += 3                                              # step into the last chord
                if voice == 'B' and long_last_bar and (z, d, ch) == events[-1] and p % 12 != ROOT[ch]:
                    c += 40                                             # the bass ends on the root
                if voice == 'B' and strong and z % 4 == 0 and p % 12 != ROOT[ch]:
                    c += 3
                for t in onsets(z, d):
                    gt = (t % 4) in (0, 2)
                    for v in fixed:
                        o = sounding(v, t)
                        if o is None:
                            continue
                        ic = abs(p - o) % 12
                        is_bass = v == 'B' or ORDER.index(v) > ORDER.index(voice) and all(
                            sounding(u, t) is None for u in ORDER[ORDER.index(v) + 1:] if u in fixed)
                        if ic in (1, 2, 6, 10, 11):
                            if suspension and t == z:                   # the clash of a suspension is on purpose...
                                if ic in (1, 11):
                                    c += 20                             # ...but the resolution note should not sound in another voice (minor 9th/2nd is harsh)
                                continue
                            c += 30 if gt else (4 if q is not None and abs(p - q) <= 2 else 30)
                        elif ic == 5 and (is_bass or voice == 'B'):
                            c += 6
                        if p == o:
                            c += 6
                        if (ORDER.index(v) < ORDER.index(voice) and p > o) or (ORDER.index(v) > ORDER.index(voice) and p < o):
                            c += 12
                        if t == z and q is not None:                    # parallel fifths / octaves
                            o0 = sounding(v, z - 0.01)
                            if (o0 is not None and o0 != o and q != p and (abs(q - o0) % 12) == ic and ic in (0, 7)
                                    and (p - q) * (o - o0) > 0):
                                c += 25
                            if o0 is not None and (p - q) * (o - o0) < 0:
                                c -= 2.0 if cadence else 0.7            # contrary motion (voices closing in at the cadence)
                new.append((c, path + [p], sus + [suspension]))
        new.sort(key=lambda x: x[0])
        beam = new[:200]
    c, path, sus = beam[0]
    out = []
    for (z, d, ch), p, g in zip(events, path, sus):
        if g:                                                       # tie, the note is held
            out[-1] = (out[-1][0], out[-1][1] + d, p)
            SUSPENSIONS.append((voice, z, name(p), ch))
        else:
            out.append((z, d, p))
    return out, c


SUSPENSIONS = []


def compose():
    voices = {v: [] for v in ORDER}
    chord_time = []
    sections = []
    bar = 1                                                         # 1 bar of wind as the opening
    for title, chords, fixed, free in PLAN:
        sections.append((title, bar))
        for k, a in enumerate(chords):
            chord_time.append((bar + k, a))
        for v, nt in fixed.items():
            z = bar * 4
            for m, d in nt:
                voices[v].append((z, d, m))
                z += d
        for v in free:
            written = {u: voices[u] for u in ORDER if voices[u] and u != v}
            nt, cost = write_voice(v, bar, chords, written, True)
            voices[v] += nt
        bar += len(chords)
    return voices, chord_time, sections, bar


VOICES, CHORD_TIME, SECTIONS, LAST_BAR = compose()
GOTHIC4 = [[45, 52, 60, 64], [41, 48, 57, 60], [50, 57, 65, 69], [40, 47, 56, 59]]
for _v in ORDER:                                                   # last chord, fermata (held for 2 bars)
    if VOICES[_v]:
        z_, d_, m_ = VOICES[_v][-1]
        VOICES[_v][-1] = (z_, d_ + 4, m_)
CODA = LAST_BAR
T_END = (CODA + 1) * BAR
T = T_END + 22.0
N = int(T * FS)
import gothic as _g
_g.N = N                                                           # so fm_notes/cathedral use the same length


# ---------------------------------------------------------------- sound generation
def bowl_voice(notes, det_c=3.0, pan=0.5):
    """bowed bowl voice. A held note moves, it swells (peak at ~40 %), eases down to 65 %, 0.2 Hz breathing.
    When the next note starts it dies in 0.7 s."""
    # bowl tuned to the harmonics (the old 2.71 mode sat 176 cent below the 3rd harmonic and clashed by a semitone)
    modes = [(1.0, 1.0, 1.0), (2.0, 0.25, 0.8), (3.0, 0.4, 0.72), (5.02, 0.2, 0.48), (8.03, 0.1, 0.32), (12.0, 0.05, 0.2)]
    l = np.zeros(N)
    r = np.zeros(N)
    for z, d, m in notes:
        t0 = z * V
        dd = d * V
        a = int(t0 * FS)
        b = min(int((t0 + dd + 4) * FS), N)
        tt = np.arange(b - a) / FS
        x_in = min(0.8, 0.4 * dd)
        peak = 0.4 * dd
        swell = np.sin(np.pi / 2 * np.clip(tt / x_in, 0, 1)) ** 2
        ease = np.where(tt < peak, 1.0, 0.65 + 0.35 * np.exp(-(tt - peak) / (0.5 * dd)))
        breath = 1 + 0.08 * np.sin(2 * np.pi * 0.2 * tt + RNG.random() * 6)
        bow = swell * ease * breath * np.clip((dd + 0.3 - tt) / 0.4, 0, 1)
        decay = np.where(tt < dd, 1.0, np.exp(-(tt - dd) / 0.7))
        for chan, det in ((l, 1.0), (r, 2 ** (det_c / 1200))):
            x = bow * RNG.standard_normal(len(tt))
            y = np.zeros(len(tt))
            f0 = hz(m) * det
            for ratio, gain, tk in modes:
                f = f0 * ratio
                if f > FS / 2.2:
                    continue
                w = 2 * np.pi * f / FS
                rr = np.exp(-1 / (2.5 * tk * FS))
                y += gain * (1 - rr) * 2 * np.sin(w) * lfilter([1], [1, -2 * rr * np.cos(w), rr * rr], x)
            chan[a:b] += y * decay
    return l * np.sqrt(1 - pan) * 1.41, r * np.sqrt(pan) * 1.41


def bass_organ():
    nt = [(z * V, d * V, m, 1.0) for z, d, m in VOICES['B']]
    return fm_notes(nt, ind0=0.8, x=0.25, ratio=1.0, det_c=2.0)   # ratio 1 is harmonic (the 1.414 sidebands at 0.41f, 1.83f... are out of tune)


def gothic_chords():
    nt = []
    for k, ch in enumerate(GOTHIC4):
        for m in ch:
            nt.append((k * BAR, BAR, m, 1.0))
    for k, ch in enumerate(GOTHIC4):
        for m in ch:
            nt.append(((CODA + k * 0.5) * BAR, BAR / 2, m, 1.0))
    l, r = fm_notes(nt, ind0=1.2, x=0.6, det_c=2.5)
    last = [((CODA + 2) * BAR, 4 * BAR, m, 1.0) for m in (45, 52, 57, 64)]              # open fifth on A
    l2, r2 = fm_notes(last, ind0=1.0, x=3.0, det_c=2.5)
    return l + l2, r + r2


def fm_under():
    """as in gothic.py, the FM metal chords of the intro/coda go on quietly and far away (next room) under the voices.
    No bass note, index 0.5, 1.5 kHz low-pass, mostly cathedral reverb. Merges with the intro and the coda over 8 s."""
    t1 = SECTIONS[0][1] * BAR
    t2 = CODA * BAR
    notes = []
    for o, a in CHORD_TIME:
        for pc in sorted(CHORD[a][0]):
            notes.append((o * BAR, BAR, 52 + (pc - 52) % 12))       # between E3 and D#4
    l, r = fm_notes(notes, ind0=0.5, x=1.0, det_c=2.5)
    t = np.arange(N) / FS
    g = np.clip((t - (t1 - 6)) / 8.0, 0, 1) * np.clip((t2 + 6 - t) / 8.0, 0, 1)
    dyn = {'tenor subject': 0.28, 'alto answer': 0.35, 'soprano subject': 0.45, 'bass subject': 0.55, 'drama': 0.75, 'final entry': 0.6}
    g *= np.interp(t, [o * BAR + 4 for a, o in SECTIONS], [dyn[a] for a, o in SECTIONS])
    b, a = butter(2, 1500 / (FS / 2))
    l, r = lfilter(b, a, l * g), lfilter(b, a, r * g)
    yl, yr = cathedral_reverb(l), cathedral_reverb(r, True)
    k = np.sqrt(np.mean(l ** 2) / np.mean(yl ** 2))
    return 0.3 * l + k * yl, 0.3 * r + k * yr


def light_wind():
    cz = [(o * BAR, BAR, [45] + [p + 60 for p in sorted(CHORD[a][0])]) for o, a in CHORD_TIME]
    cz = [(0, 1 * BAR, [45, 57, 60, 64])] + cz + [(CODA * BAR, 3 * BAR, [45, 57, 60, 64])]
    l, r = wind(cz, N, narrow=3.0, wide=0.3)
    t = np.arange(N) / FS
    p = 0.3 * np.sin(2 * np.pi * t / 23.0)
    return l * (1 + p), r * (1 - p)


def rms1(l, r):
    s = np.sqrt(0.5 * (l.std() ** 2 + r.std() ** 2)) + 1e-12
    return l / s, r / s


if __name__ == '__main__':
    t0 = time.time()
    with open(os.path.join(HERE, 'requiem_notes.txt'), 'w', encoding='utf8') as f:
        for (title, o), chords in zip(SECTIONS, [p[1] for p in PLAN]):
            f.write(f'== {title} (bar {o + 1}), chords {" ".join(chords)}\n')
            for v in ORDER:
                nt = [f'{name(m)}({d:g})' for z, d, m in VOICES[v] if o * 4 <= z < (o + len(chords)) * 4]
                if nt:
                    f.write(f'  {v}  {" ".join(nt)}\n')
    print(open(os.path.join(HERE, 'requiem_notes.txt'), encoding='utf8').read())
    print('suspensions (voice, beat, note, chord)', SUSPENSIONS)
    LAYERS = [('wind', light_wind, -30, 0.3), ('fm under', fm_under, -45, 0.3),
              ('S', lambda: bowl_voice(VOICES['S'], pan=0.45), -23, 0.6), ('A', lambda: bowl_voice(VOICES['A'], pan=0.65), -25, 0.6),
              ('T', lambda: bowl_voice(VOICES['T'], pan=0.3), -25, 0.6), ('B', bass_organ, -21, 0.5)]
    L = np.zeros(N)
    R = np.zeros(N)
    SL = np.zeros(N)
    SR = np.zeros(N)
    layer = {}
    for title, f, db, send in LAYERS:
        l, r = rms1(*f())
        g = 10 ** (db / 20)
        l, r = l * g, r * g
        layer[title] = (l, r)
        L += l
        R += r
        SL += l * send
        SR += r * send
        print(f'{title:10s} {time.time() - t0:.1f} s', flush=True)
    yl = cathedral_reverb(SL)
    yr = cathedral_reverb(SR, True)
    k = np.sqrt(np.mean(SL ** 2) / np.mean(yl ** 2))
    L = np.tanh(1.1 * (0.8 * L + 1.1 * k * yl))
    R = np.tanh(1.1 * (0.8 * R + 1.1 * k * yr))
    fade = np.clip((T - np.arange(N) / FS) / 8.0, 0, 1) ** 1.5
    L, R = L * fade, R * fade
    m = max(np.abs(L).max(), np.abs(R).max())
    L, R = L / m * 0.89, R / m * 0.89
    save('requiem.wav', L, R)
    print(f'requiem.wav {T:.0f} s of audio, {time.time() - t0:.1f} s to compute')
    bounds = [o * BAR for a, o in SECTIONS] + [CODA * BAR, T_END]
    for (title, a), b in zip([('intro', 0)] + [(x, o * BAR) for x, o in SECTIONS] + [('coda', CODA * BAR)],
                             ([SECTIONS[0][1] * BAR] + bounds[1:])):
        s = slice(int(a * FS), int(b * FS))
        top = np.sqrt(np.mean(L[s] ** 2 + R[s] ** 2) / 2) * m / 0.89
        print(f'{title:16s}', ' '.join(f'{k_} {20 * np.log10(np.sqrt(np.mean(x[0][s] ** 2)) / top + 1e-9):.0f}' for k_, x in layer.items()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw=dict(height_ratios=[1.2, 1]))
    for v, c in zip(ORDER, ('C3', 'C1', 'C2', 'C0')):
        for z, d, mm in VOICES[v]:
            ax[0].plot([z * V, (z + d) * V - 0.08], [mm, mm], color=c, lw=3, solid_capstyle='butt')
        ax[0].plot([], [], color=c, lw=3, label=v)
    for title, o in SECTIONS:
        ax[0].axvline(o * BAR, color='k', lw=0.5)
        ax[0].text(o * BAR + 0.5, 77, title, fontsize=8)
    ax[0].set_yticks(range(40, 78, 2))
    ax[0].set_yticklabels([name(x) for x in range(40, 78, 2)], fontsize=7)
    ax[0].legend(fontsize=8, ncol=4, loc='lower left')
    ax[0].set_xlim(0, T)
    ax[0].set_title('requiem, four voices (piano roll)')
    ax[1].specgram(0.5 * (L + R), NFFT=4096, Fs=FS, noverlap=3072, cmap='magma', vmin=-120)
    ax[1].set_yscale('symlog', linthresh=200)
    ax[1].set_ylim(40, 12000)
    ax[1].set_xlim(0, T)
    ax[1].set_xlabel('s')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'requiem.png'), dpi=95)
