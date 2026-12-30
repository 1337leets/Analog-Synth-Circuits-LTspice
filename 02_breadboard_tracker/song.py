"""The song, written once, turned into the MCU pin signals as LTspice PWL files ("time voltage").

The patterns are the same as in 01_behavioral_tracker/analog_tracker.py. Run: python song.py
  cv_lead.txt  (PA4, DAC, 1 V/octave, 0 V = C4)     gate_lead.txt (PC0, 0/3.3 V)
  cv_bass.txt  (PA5, DAC, 1 V/octave, 0 V = C2)     gate_bass.txt (PC1, 0/3.3 V)
  kick_song.txt (PC2, 2 ms)   hat_song.txt (PC3, 4 ms)
The same table can later produce the note and timing arrays for the STM32 firmware.
"""
BPM = 110
LEAD = """A4 - . C5 - . E5 -  D5 - C5 - B4 - G4 - |
          A4 - . E4 - . A4 -  B4 - C5 - D5 - B4 - |
          C5 - . E5 - . A5 -  G5 - E5 - D5 - C5 - |
          B4 - C5 - D5 - G#4 - A4 - - - - - . ."""
BASS = """A2 . A2 . A3 . A2 .  G2 . G2 . G3 . G2 . |
          F2 . F2 . F3 . F2 .  G2 . G2 . G3 . G2 . |
          A2 . A2 . A3 . A2 .  C3 . C3 . G2 . G2 . |
          E2 . E2 . E3 . E2 .  A2 - - - - - . ."""
KICK = "x . . . x . . . x . . . x . . . | " * 4
HAT = ". . x . . . x . . . x . . x x . | " * 4
STEP = 60 / BPM / 4
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
VGATE = 3.3


def steps(p):
    return [h for h in p.split() if h != '|']


def octave(n):
    """C4 = 0, one unit = one octave"""
    return (int(n[-1]) - 4) + (NOTE[n[0].upper()] + n.count('#') - n[1:].count('b')) / 12


def notes(p, delay):
    """[(start, end, note)], end = key release (note length - 12 ms)"""
    h = steps(p)
    out = []
    i = 0
    while i < len(h):
        if h[i] in '.-':
            i += 1
            continue
        j = i + 1
        while j < len(h) and h[j] == '-':
            j += 1
        out.append((i * STEP + delay, j * STEP - 12e-3, h[i]))
        i = j
    return out


def cv_gate(p, delay, zero):
    """zero is the octave that maps to 0 V (lead C4 = 0, bass C2 = -2)"""
    cv, gate = [], [(0, 0)]
    last = None
    for a, b, n in notes(p, delay):
        v = octave(n) - zero
        cv += [(0, v)] if last is None else [(a - 1e-4, last), (a, v)]
        gate += [(a, 0), (a + 1e-5, VGATE), (b, VGATE), (b + 1e-5, 0)]
        last = v
    return cv, gate


def hits(p, delay, length):
    g = [(0, 0)]
    for i, h in enumerate(steps(p)):
        if h == 'x':
            a = i * STEP + delay
            g += [(a, 0), (a + 1e-5, VGATE), (a + length, VGATE), (a + length + 1e-5, 0)]
    return g


def write(fn, pts):
    open(fn, 'w').write('\n'.join(f'{t:.6f} {v:.6f}' for t, v in pts) + '\n')


def duration():
    return max(len(steps(p)) for p in (LEAD, BASS, KICK, HAT)) * STEP + 0.3


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    cv, g = cv_gate(LEAD, 1.03e-3, 0)
    write('cv_lead.txt', cv)
    write('gate_lead.txt', g)
    cv, g = cv_gate(BASS, 1.37e-3, -2)
    write('cv_bass.txt', cv)
    write('gate_bass.txt', g)
    write('kick_song.txt', hits(KICK, 1.71e-3, 2e-3))
    write('hat_song.txt', hits(HAT, 2.09e-3, 4e-3))
    print(f'written, the song lasts {duration():.2f} s')
