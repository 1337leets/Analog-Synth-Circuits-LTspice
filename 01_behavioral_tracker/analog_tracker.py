#!/usr/bin/env python3
"""ANALOG TRACKER, a text pattern turned into an LTspice circuit.

usage: python analog_tracker.py   -> writes analog_tracker.cir
Open it in LTspice and press Run, analog_tracker.wav appears in the same folder.

Pattern rules (every column is a 16th note)
  C4, F#3, Bb2  press the key      -  hold it      .  release / rest
  x in the drums is a hit          |  only for the eye, ignored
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

LEVEL = dict(lead=0.25, bass=0.28, kick=0.32, hat=0.17)
# ---------------------------------------------------------------
STEP = 60 / BPM / 4
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def steps(p):
    return [h for h in p.split() if h != '|']


def volt(n):
    """1 V/octave, C4 = 0 V"""
    semis = NOTE[n[0].upper()] + n.count('#') - n[1:].count('b')
    return (int(n[-1]) - 4) + semis / 12


def pwl(name, node, points):
    s = [f"V{name} {node} 0 PWL("]
    for i in range(0, len(points), 5):
        s.append("+ " + " ".join(f"{t:.6f} {v:.6f}" for t, v in points[i:i + 5]))
    return "\n".join(s + ["+ )"])


def keys(name, pattern):
    """Turns the notes into two control voltages, cv (pitch) and gate (key)"""
    h = steps(pattern)
    cv = []
    gate = [(0, 0)]
    i = 0
    last = None
    while i < len(h):
        if h[i] in '.-':
            i += 1
            continue
        j = i + 1
        while j < len(h) and h[j] == '-':
            j += 1
        a, b, v = i * STEP + (1.03e-3 if name == 'lead' else 1.37e-3), j * STEP - 12e-3, volt(h[i])
        cv += [(0, v)] if last is None else [(a - 1e-4, last), (a, v)]
        gate += [(a, 0), (a + 1e-4, 1), (b, 1), (b + 1e-4, 0)]
        last = v
        i = j
    if last is None:
        cv = [(0, 0)]
    return pwl(f"cv_{name}", f"cv_{name}", cv) + "\n" + pwl(f"gate_{name}", f"gate_{name}", gate)


def hits(name, pattern, length):
    g = [(0, 0)]
    for i, h in enumerate(steps(pattern)):
        if h == 'x':
            a = i * STEP + (1.71e-3 if name == 'kick' else 2.09e-3)
            g += [(a, 0), (a + 1e-5, 1), (a + length, 1), (a + length + 1e-5, 0)]
    return pwl(f"gate_{name}", f"gate_{name}", g)


def melodic(name, r_attack, r_release, r_filter):
    return f"""
* ===== {name.upper()} =====
{keys(name, LEAD if name == 'lead' else BASS)}
* Exponential converter + current source, I = C * 0.95 V * f,  f = 261.63 * 2^cv
B{name}1 0 osc_{name} I=10n*0.95*261.63*exp(0.693147*V(cv_{name}))
C{name}1 osc_{name} 0 10n
* Schmitt trigger, sets at 1 V and releases at 0.05 V -> sawtooth
B{name}s s_{name} 0 V=0.5+0.5*tanh(400*(V(osc_{name})-0.525+0.95*(V(k_{name})-0.5)))
R{name}g s_{name} k_{name} 1k
C{name}g k_{name} 0 1n
* Discharge transistor (100 ohm while the Schmitt is on)
B{name}d osc_{name} 0 I=V(osc_{name})*V(k_{name})*V(k_{name})/100
.ic V(osc_{name})=0.1 V(k_{name})=0
* Key, charges C while held (attack) and lets it discharge on release
Vkey_{name} t1_{name} 0 1
S{name}2 t1_{name} t2_{name} gate_{name} 0 KEY
R{name}a t2_{name} env_{name} {r_attack}
C{name}2 env_{name} 0 1u
C{name}p t2_{name} 0 100p
R{name}b env_{name} 0 {r_release}
* VCA + low-pass filter
B{name}2 vca_{name} 0 V=2*(V(osc_{name})-0.525)*V(env_{name})
R{name}f vca_{name} f_{name} {r_filter}
C{name}f f_{name} 0 10n
"""


n = max(len(steps(p)) for p in (LEAD, BASS, KICK, HAT))
for name, p in dict(LEAD=LEAD, BASS=BASS, KICK=KICK, HAT=HAT).items():
    if len(steps(p)) != n:
        print(f"WARNING {name} has {len(steps(p))} steps, the longest channel has {n}")
T = n * STEP + 0.3

hat_osc = "\n".join(
    f"Bh{i} h{i} 0 V=tanh(20*sin(6.283185*{f}*time))\nRh{i} h{i} hmix 10k"
    for i, f in enumerate((205.3, 304.4, 369.6, 522.7, 540, 800)))
L = LEVEL
circuit = f"""* ANALOG TRACKER, written by analog_tracker.py, {BPM} BPM
.model KEY SW(Ron=1 Roff=1G Vt=0.5 Vh=0.1)
{melodic('lead', '8k', '90k', '4.7k')}{melodic('bass', '5k', '70k', '22k')}
* ===== KICK, DAMPED OSCILLATOR (55 Hz, envelope time constant 80 ms) =====
{hits('kick', KICK, 2e-3)}
Bk 0 kick I=0.6m*V(gate_kick)
Lk kick 0 8.37 Rser=1m
Ck kick 0 1u
Rk kick 0 40k

* ===== HAT, 6 unrelated square waves + high-pass =====
{hits('hat', HAT, 4e-3)}
{hat_osc}
Chp hmix hhp 2.2n
Rhp hhp 0 10k
Vkey_hat th1 0 1
Shat th1 th2 gate_hat 0 KEY
Rha th2 env_hat 500
Cthp th2 0 100p
Che env_hat 0 1u
Rhb env_hat 0 25k

* ===== MIXER, LTspice takes +-1 V as full scale =====
Bmix audio 0 V={L['lead']}*V(f_lead)+{L['bass']}*V(f_bass)+{L['kick']}*V(kick)+{L['hat']}*8*V(hhp)*V(env_hat)

.tran 5u {T:.3f} 0 5u
.save V(audio)
.options plotwinsize=0 method=gear
.wave analog_tracker.wav 16 44.1k V(audio)
.end
"""
open("analog_tracker.cir", "w").write(circuit)
print(f"analog_tracker.cir written, {n} steps, {T:.1f} seconds")
