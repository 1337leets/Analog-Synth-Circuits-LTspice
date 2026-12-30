# Plays the lead of the whole song with the digital model.  python song_lead.py -> song_lead_*.wav
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '02_breadboard_tracker'))
import song
from analog_lead import lead, from_notes, write_wav

FS = 44100
NOTES = [(a, b, 261.63 * 2 ** song.octave(n)) for a, b, n in song.notes(song.LEAD, 1.03e-3)]
SETTINGS = dict(unfiltered=dict(LMIX=0), blend=dict(LMIX=0.5), filtered=dict(LMIX=1),
                space=dict(LMIX=1, RESO=1, DECAY=0.7), dry=dict(LMIX=1, RESO=0, DECAY=0))
if __name__ == '__main__':
    gate, freq = from_notes(NOTES, song.duration(), FS)
    for name, s in SETTINGS.items():
        t = time.time()
        x = lead(gate, freq, FS, **s)['line']
        write_wav(os.path.join(HERE, f'song_lead_{name}.wav'), x, FS, 2.5)
        print(f'{name:10s} {len(x) / FS:.2f} s of audio, {time.time() - t:.1f} s to compute, peak {abs(x).max() * 2.5:.2f}')
