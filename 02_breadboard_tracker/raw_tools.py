"""Helpers for the measurement scripts: a lazy reader for large binary LTspice .raw files and a few measurements."""
import os
import numpy as np


class _Lazy(dict):
    """Converts a column to float only when it is used, so a large raw file never sits in RAM at once."""

    def __init__(self, d, names):
        super().__init__()
        self.d = d
        self.m = {n.lower(): n for n in names}

    def __missing__(self, k):
        v = self.d[self.m[k]].astype(float)
        self[k] = v
        return v

    def __contains__(self, k):
        return dict.__contains__(self, k) or k in self.m

    def __iter__(self):
        return iter(['t'] + list(self.m))


def read_raw(fn):
    b = open(fn, 'rb').read(200000)
    key = 'Binary:\n'.encode('utf-16le')
    i = b.find(key)
    h = b[:i].decode('utf-16le')
    nv = int(h.split('No. Variables:')[1].split()[0])
    npnt = int(h.split('No. Points:')[1].split()[0])
    names = [line.split('\t')[2] for line in h.split('Variables:\n')[1].strip().split('\n')[:nv]]
    dt = np.dtype([('t', '<f8')] + [(n, '<f4') for n in names[1:]])
    npnt = min(npnt, (os.path.getsize(fn) - i - len(key)) // dt.itemsize)   # file of an unfinished run
    d = np.memmap(fn, dt, 'r', offset=i + len(key), shape=(npnt,))
    out = _Lazy(d, names[1:])
    dict.__setitem__(out, 't', np.abs(d['t'].astype(float)))
    return out


def window(d, a, b, *keys):
    m = (d['t'] >= a) & (d['t'] <= b)
    return [d['t'][m]] + [d[k.lower()][m] for k in keys]


def frequency(t, x, level):
    up = np.where((x[:-1] < level) & (x[1:] >= level))[0]
    return (len(up) - 1) / (t[up[-1]] - t[up[0]])


def bands(x, fs):
    """Share of the energy below 2 kHz, 2 to 6 kHz and 6 to 22 kHz, in percent."""
    s = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    total = s[f > 20].sum()
    return [s[(f >= a) & (f < b)].sum() / total * 100 for a, b in ((20, 2000), (2000, 6000), (6000, 22000))]


def time_avg(t, x):
    """Time-weighted mean. LTspice steps are not evenly spaced (dense at edges), so a plain mean() is wrong."""
    return float(np.sum(0.5 * (x[1:] + x[:-1]) * np.diff(t)) / (t[-1] - t[0]))


def default_png(name):
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', 'docs', 'images', name)
