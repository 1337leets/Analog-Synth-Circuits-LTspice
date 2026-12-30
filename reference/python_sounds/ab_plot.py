# ab_digital.wav and ab_circuit.wav, same frequencies and RMS -> ab_comparison.png
import os
import wave
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load(fn):
    w = wave.open(os.path.join(HERE, fn))
    x = np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32768
    return x.reshape(-1, 2).mean(1), w.getframerate()


INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
fig, ax = plt.subplots(2, 2, figsize=(15, 8), gridspec_kw=dict(height_ratios=[1, 1.3]))
for j, (fn, title, c) in enumerate((('ab_digital.wav', 'Software (at the frequencies of the circuit)', '#257de0'),
                                    ('ab_circuit.wav', 'Circuit, XOR + OTA VCO + LFO + portamento + wide stereo', '#6a4ce2'))):
    x, fs = load(fn)
    s = x[int(1 * fs):int(3.5 * fs)]
    X = np.abs(np.fft.rfft(s * np.hanning(len(s))))
    f = np.fft.rfftfreq(len(s), 1 / fs)
    X = 20 * np.log10(X / X.max() + 1e-9)
    cen = np.sum(f * 10 ** (X / 10)) / np.sum(10 ** (X / 10))
    ax[0, j].plot(f, X, color=c, lw=1.0)
    ax[0, j].set_xscale('log')
    ax[0, j].set_xlim(40, 8000)
    ax[0, j].set_ylim(-70, 3)
    ax[0, j].set_title(title + '  A, 1 to 3.5 s', color=INK, fontsize=10, loc='left')
    ax[0, j].set_xlabel(f'Hz  |  spectral centroid {cen:.0f} Hz', color=INK2)
    ax[0, j].set_ylabel('dB', color=INK2)
    ax[1, j].specgram(x, NFFT=4096, Fs=fs, noverlap=3072, cmap='Greys', vmin=-110)
    ax[1, j].set_yscale('symlog', linthresh=200)
    ax[1, j].set_ylim(40, 6000)
    ax[1, j].set_xlabel('s  (A - F - D - E, 4 s each)', color=INK2)
    ax[1, j].set_ylabel('Hz', color=INK2)
    print(title, round(cen))
for a in ax.flat:
    a.tick_params(colors=INK2, labelsize=8)
    a.grid(color=GRID, lw=0.6)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        a.spines[sp].set_color(GRID)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'ab_comparison.png'), dpi=95)
