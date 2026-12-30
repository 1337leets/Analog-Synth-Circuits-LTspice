# Listening comparison. The software rebuilds texture_ringmod at the frequencies MEASURED in the circuit and with the
# same chord order (A F D E, 4 s each), and brings it to the same RMS as the circuit output.
#   -> ab_digital.wav, ab_circuit.wav, ab_sequence.wav (digital, 1 s of silence, circuit)
# Needs ../../03_xor_ring_modulator/xor_texture_full_line.wav, written by a run of xor_texture_full.asc.
import json
import os
import wave
import numpy as np
import chord_textures as A

HERE = os.path.dirname(os.path.abspath(__file__))
RM = os.path.join(HERE, '..', '..', '03_xor_ring_modulator')
F = json.load(open(os.path.join(RM, 'measured_frequencies.json')))    # the 6 oscillator frequencies measured in the circuit, per note
f0 = [F[str(k)][0] for k in range(4)]                                  # root (ratio 1) frequencies
m = [69 + 12 * np.log2(f / 440) for f in f0]                           # fractional MIDI
N = int(16 * A.FS)
l, r = A.ringmod([(4.0 * k, 4.0, [m[k]]) for k in range(4)], N)
w = wave.open(os.path.join(RM, 'xor_texture_full_line.wav'))
yy = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, 2) / 32768
yl, yr = yy[:N, 0] - yy[:N, 0].mean(), yy[:N, 1] - yy[:N, 1].mean()


def rms(*x):
    return np.sqrt(np.mean(np.concatenate(x) ** 2))


target = 0.12
g = target / rms(l, r)
l, r = l * g, r * g
gy = target / rms(yl, yr)
yl, yr = yl * gy, yr * gy
f = np.clip(np.arange(N) / (0.3 * A.FS), 0, 1) * np.clip((N - np.arange(N)) / (0.5 * A.FS), 0, 1)
l, r, yl, yr = l * f, r * f, yl * f, yr * f
A.save('ab_digital.wav', l, r)
A.save('ab_circuit.wav', yl, yr)
z = np.zeros(int(A.FS))
A.save('ab_sequence.wav', np.concatenate([l, z, yl]), np.concatenate([r, z, yr]))
print('L/R correlation  digital %.2f circuit %.2f' % (np.corrcoef(l[44100:], r[44100:])[0, 1], np.corrcoef(yl[44100:], yr[44100:])[0, 1]))
print('root frequencies (circuit)', [round(x, 1) for x in f0],
      '| peak digital %.2f circuit %.2f' % (max(abs(l).max(), abs(r).max()), max(abs(yl).max(), abs(yr).max())))
