# All chord textures on top of each other  texture_*_chords.wav (loops) -> texture_all_chords.wav, texture_all_electronic.wav
import numpy as np
from chord_textures import load, save, normalize, FS

NAMES = ['fm_metal', 'bowls', 'ringmod', 'wind']
D = {a: load(f'texture_{a}_chords.wav') for a in NAMES}
n = min(len(l) for l, r in D.values())


def rms(l, r):
    return np.sqrt(0.5 * (np.mean(l[:n] ** 2) + np.mean(r[:n] ** 2)))


def mix(db, repeat=3):
    L = np.zeros(n)
    R = np.zeros(n)
    for a in NAMES:
        l, r = D[a]
        g = 10 ** (db[a] / 20) / rms(l, r)
        L += g * l[:n]
        R += g * r[:n]
    L, R = np.tile(L, repeat), np.tile(R, repeat)                    # the textures loop
    t = np.arange(len(L)) / FS
    f = np.clip(t / 4, 0, 1) * np.clip((t[-1] - t) / 6, 0, 1)        # 4 s fade in, 6 s fade out
    L, R = L * f, R * f
    top = np.sqrt(np.mean(L ** 2 + R ** 2) / 2)
    print(' '.join(f'{a} {20 * np.log10(10 ** (db[a] / 20) / top * np.mean(f ** 2) ** 0.5):.0f} dB' for a in NAMES), f'| {len(L) / FS:.0f} s')
    return normalize(L, R, 0.85)


print('loop', n / FS, 's')
save('texture_all_chords.wav', *mix(dict(fm_metal=-12, bowls=-13, ringmod=-19, wind=-17)))        # organ + bowls in front
save('texture_all_electronic.wav', *mix(dict(fm_metal=-15, bowls=-17, ringmod=-14, wind=-19)))    # ringmod in front
