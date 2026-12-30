# Compares the digital model with LTspice results (the lead alone, first 2.2 s).
#   python validate_model.py   -> table + validation.png + model_*.wav
# The LTspice references in ltspice_lead/ come from lead_bass.asc with the pot settings below.
import os
import sys
import time
import wave
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '02_breadboard_tracker'))
import song
from analog_lead import lead, from_notes, write_wav

FS = 44100
LENGTH = 2.2
NOTES = [(a, b, 261.63 * 2 ** song.octave(n)) for a, b, n in song.notes(song.LEAD, 1.03e-3)]
# (name, model settings, LTspice wav, start time of the LTspice wav)
CASES = [('unfiltered (pot 0)', dict(LMIX=0), 'lead_unfiltered.wav', 0.01),
         ('default', dict(LMIX=1, RESO=0.62, DECAY=0.3), 'lead_filter_default.wav', 0.005),
         ('space', dict(LMIX=1, RESO=1, DECAY=0.7), 'lead_filter_space.wav', 0.005),
         ('dry', dict(LMIX=1, RESO=0, DECAY=0), 'lead_filter_dry.wav', 0.005)]


def load(f):
    w = wave.open(f)
    return np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32768


def measure(x, t0):
    """rms, bands, brightness inside a note (spectral centroid)"""
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / FS)
    T = S[fr > 20].sum()
    b = [100 * S[(fr >= lo) & (fr < hi)].sum() / T for lo, hi in ((20, 2000), (2000, 5000), (5000, 22050))]

    def centroid(a, c):
        s = x[int((a - t0) * FS):int((c - t0) * FS)]
        S = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        f = np.fft.rfftfreq(len(s), 1 / FS)
        return (S * f).sum() / S.sum()
    nn = [(a, b) for a, b, f in NOTES if a > 0.02 and b < LENGTH - 0.05 and b - a > 0.1]
    curve = [np.mean([centroid(a + d, a + d + 0.02) for a, b in nn]) for d in (0.005, 0.03, 0.06, 0.12, 0.2)]
    return x.std(), b, curve


gate, freq = from_notes(NOTES, LENGTH, FS)
results = []
for name, settings, ref, t0 in CASES:
    t = time.time()
    m = lead(gate, freq, FS, **settings)
    sec = time.time() - t
    xm = m['line'][int(t0 * FS):] * 2.5        # the LTspice wavs are line_l * 2.5
    xr = load(os.path.join(HERE, 'ltspice_lead', ref))
    n = min(len(xm), len(xr))
    xm, xr = xm[:n], xr[:n]
    rm, bm, em = measure(xm, t0)
    rr, br, er = measure(xr, t0)
    print(f'{name:18s} ({sec:.1f} s)  rms model {rm:.3f} / LTspice {rr:.3f} ({20 * np.log10(rm / rr):+.1f} dB)')
    print(f'{"":18s} band % <2k/2-5k/5k+  model {bm[0]:.1f}/{bm[1]:.2f}/{bm[2]:.2f}   LTspice {br[0]:.1f}/{br[1]:.2f}/{br[2]:.2f}')
    print(f'{"":18s} brightness (Hz) 5/30/60/120/200 ms  model {" ".join("%.0f" % v for v in em)}   '
          f'LTspice {" ".join("%.0f" % v for v in er)}')
    write_wav(os.path.join(HERE, 'model_' + ref.replace('lead_', '')), xm, FS)
    results.append((name, xm, xr, t0))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(results), 1, figsize=(11, 2.4 * len(results)))
for k, (name, xm, xr, t0) in enumerate(results):
    a = int((0.42 - t0) * FS)
    b = a + int(0.012 * FS)
    tt = np.arange(b - a) / FS * 1e3
    ax[k].plot(tt, xr[a:b], label='LTspice', lw=1.6)
    ax[k].plot(tt, xm[a:b], label='Python model', lw=1, ls='--')
    ax[k].set_title(f'{name}, start of the C5 note (0.42 s)', fontsize=9)
    ax[k].legend(fontsize=8, loc='upper right')
ax[-1].set_xlabel('ms')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'validation.png'), dpi=110)
