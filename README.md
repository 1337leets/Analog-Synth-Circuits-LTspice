# Analog Synth Circuits | LTspice

![Breadboard tracker schematic](docs/schematics/breadboard_tracker.png)

## Overview

This project started as a question. Can a short song be played entirely by analog circuits in LTspice, with the simulator writing the sound to a wav file? I wrote the song once as a text pattern and built it twice. The first version uses behavioural sources and ideal switches so that each voice fits on one page and the idea behind it is easy to see. The second version uses only parts that I could buy and put on a breadboard with a single 5 V supply, a 74HC14, LM13700 OTAs, MCP6002 op-amps and an LM386, controlled by the DAC and GPIO pins of an STM32 Nucleo board. A third part grew out of the hi-hat. Its six square waves, multiplied in pairs by XOR gates, make a metallic texture that I built as a small ring modulator.

The `reference/python_sounds` folder holds the Python scripts I wrote alongside the circuits. They model the same voices in a few lines of NumPy, which let me try ideas in seconds instead of hours, and they ended up as a few longer pieces.

### Listening

GitHub does not play audio in the file view, so all the sounds are on a small page with players.

**[Listen to the sounds](https://1337leets.github.io/Analog-Synth-Circuits-LTspice/)**

The mp3 files are also in [`docs/audio`](docs/audio). Every sound that comes from a circuit was written by LTspice with `.wave` and was not edited afterwards, apart from the conversion to mp3.

## The song

The song is 110 BPM in A minor with a lead, a bass, a kick and a hi-hat. One column of the pattern is a 16th note.

```
LEAD = A4 - . C5 - . E5 -  D5 - C5 - B4 - G4 - |
       A4 - . E4 - . A4 -  B4 - C5 - D5 - B4 - | ...
BASS = A2 . A2 . A3 . A2 .  G2 . G2 . G3 . G2 . | ...
KICK = x . . . x . . . x . . . x . . . |
HAT  = . . x . . . x . . . x . . x x . |
```

A note name presses the key, `-` holds it and `.` releases it. `analog_tracker.py` turns the pattern into a netlist, and `song.py` turns the same pattern into the pin signals of the microcontroller as PWL files, 1 V per octave for pitch and 3.3 V for the gates.

## 1. Behavioural tracker

`01_behavioral_tracker/analog_tracker.py` writes `analog_tracker.cir`, which plays the whole song. The four schematics next to it show each voice on its own with notes on the schematic.

| Schematic | Voice | How it works |
|---|---|---|
| `lead_voice.asc` | Lead and bass | An exponential current source charges a capacitor and a Schmitt switch empties it, so f = 261.63 Hz · 2^V(cv). The envelope is a switch and an RC (8 ms attack, 90 ms release), the VCA multiplies, an RC low-pass smooths the saw |
| `kick_voice.asc` | Kick | A 2 ms current pulse strikes a damped LC tank, 55 Hz with τ = 80 ms |
| `hihat_voice.asc` | Hi-hat | Six square waves at the TR-808 frequencies are summed, a 7.2 kHz high-pass keeps the hiss, a short envelope gates it |
| `chord_shift.asc` | Chords | The six hi-hat squares moved together by one cv. With the right ratios they form a G#7 chord with two out-of-tune notes |

![Lead voice](docs/images/lead_voice.png)

The hi-hat high-pass was the part that needed the most thought, because a square wave has most of its energy in the fundamental and the hiss is only in the upper harmonics. `hpf_explained.py` draws what the filter keeps.

![What the hi-hat high-pass keeps](docs/images/hpf_explained.png)

## 2. Breadboard tracker

The second version is meant to be built. Every voice has its own block schematic and `breadboard_tracker.asc` puts all of them in one file. None of the chips I needed had an LTspice model, so I wrote the 74HC14, MCP6002, LM13700 and LM386 models in `synth_parts.lib` from their datasheets. Where the datasheet left a value open I marked it as an estimate in the file.

```
 MCU PA4 (DAC) --CV--> LEAD  VCO -> envelope -> VCA -> filter --+
     PC0       --gate-->                                         |
 MCU PA5 (DAC) --CV--> BASS  VCO -> envelope -> VCA -> filter --+--> MIXER --> LM386 --> 8 ohm
     PC1       --gate-->                                         |      |
 MCU PC2       --trig--> KICK    bridged-T resonator ------------+      +--> line out (.wave)
 MCU PC3       --trig--> HI-HAT  6x 74HC14 oscillators -> HPF -> VCA
               single +5 V supply, VMID = 2.5 V virtual ground buffered by an MCP6002
```

The microcontroller works at 3.3 V and the instruments at 5 V. A 74HC14 at 5 V does not reliably see 3.3 V as high, so no gate goes straight into a logic input. Each trigger drives a two-transistor level shifter, and the envelope peak is about 4.9 V whatever the MCU voltage is.

### Hi-hat

![Hi-hat schematic](docs/schematics/hihat.png)

One 74HC14 runs six RC oscillators at the 808 frequencies. The resistors are 1 % E96 values because E24 rounding put 522.7 Hz and 540 Hz on the same value and the beating between them disappeared. The sum goes through a 2.2 nF and 8.2 kΩ high-pass and half of an LM13700 used as a VCA.

| Target | 205.3 | 304.4 | 369.6 | 522.7 | 540 | 800 Hz |
|---|---|---|---|---|---|---|
| Simulated | 205.6 | 301.9 | 365.2 | 522.5 | 534.5 | 802.7 Hz |
| Error | +2.8 | −14.5 | −21.0 | −0.7 | −17.8 | +5.8 cent |

For a hi-hat the exact pitch matters less than the frequencies staying apart. The 522.5 and 534.5 Hz pair beats at 12 Hz. The envelope decays with τ = 25 ms, the line output peaks at 0.65 V and the block draws 3 mA on average. The breadboard hi-hat puts half of its energy above 6 kHz and the behavioural one about a quarter, so the real one sounds brighter.

![Hi-hat measurements](docs/images/hihat.png)

### Kick

The kick is a multiple feedback band-pass around one MCP6002, struck by a 2 ms pulse from the MCU. With C1 = C2 = 100 nF, R3 = 820 kΩ and R2 = 1.05 kΩ it rings at 54.6 Hz with τ = 81 ms, close to the behavioural LC kick, and draws 0.5 mA.

![Kick measurements](docs/images/kick.png)

### VCO

The lead and the bass use the same VCO with different capacitors. A matched 2N3904 pair turns the control voltage into an exponential current. A 100 kΩ and 1.8 kΩ divider brings 1 V per octave down to the 18 mV per octave that the pair needs, and both bases sit at 1.0 V so that a single 5 V supply is enough. The current discharges a capacitor and a 74HC14 with a diode resets it, so the output is a sawtooth.

![VCO test schematic](docs/schematics/vco_test.png)

`vco_test.asc` steps the control voltage over the range of the song. The slope comes out as 1.0009 octaves per volt. After trimming the base pitch the error stays between −6.9 and +3.8 cent.

![VCO measurements](docs/images/vco.png)

The weak point is temperature. At +10 °C the scale drops by 33 cent per octave, because the 18 mV per octave is kT/q · ln 2. Instead of a heated transistor pair I plan to let the MCU measure each VCO at start-up with a timer input and correct the DAC values, which costs two resistors per VCO.

### Lead, bass and the filter

`lead_bass.asc` has both voices with their envelopes and VCAs, driven by the song files, and runs in about 35 minutes. The envelope has a 7.8 ms attack and a 91 ms release for the lead and 4.8 ms and 65 ms for the bass. This file uses the default tolerance, so the lead comes out +8.1 cent sharp on average and the bass +0.9 cent, with the worst note at 14 cent. Part of that is the simulation artefact described under Whole song below, and the rest is trimmed with the base pitch trimmer.

In `breadboard_tracker.asc` the lead also has a two-pole OTA low-pass whose cutoff follows its own envelope, with knobs for resonance (`RESO`) and decay (`DECAY`), and a blend pot (`LMIX`) between the plain and the filtered lead. The settings on the listening page come from these knobs.

![Lead and bass measurements](docs/images/lead_bass.png)

### Mixer and speaker

![Mixer test schematic](docs/schematics/mixer_test.png)

An inverting summer referred to VMID mixes the four voices without coupling capacitors, because every voice swings around VMID. The line output feeds `.wave` and an LM386 drives an 8 Ω speaker. `mixer_test.asc` plays the recorded block outputs through this stage so that it can run in under a minute. The mix stays between 1.28 and 3.76 V with no clipping, the speaker gets 11.5 mW on average and 149 mW at the peaks, and the 5 V rail moves by 27 mV when the LM386 output stage pulls current.

![Mixer measurements](docs/images/mixer.png)

### Whole song

The full song in `breadboard_tracker.asc` took between three and four hours to simulate. Two things were needed to make the result trustworthy. With the default tolerance the reset level of the 74HC14 moved by ±20 mV from cycle to cycle, which showed up as 10 cent of jitter and a false +7 cent shift, so the file uses `reltol=1e-5`. The large circuit also gave a singular matrix at t = 0 with `uic`, and `startup` with a few `.ic` values solved it.

| | Result |
|---|---|
| Lead, 26 notes | +4.4 cent average, −3 to +10 cent |
| Bass, 29 notes | −1.0 cent average, −10 to +10 cent |
| 5 V current | 25.5 mA average, 140 mA peak |
| Line output | 0.68 V peak |

## 3. XOR ring modulator

`ring_modulator.asc` is the simple version. A square carrier flips the sign of a note many times per second, so the output holds the sidebands around the carrier instead of the note. A 74HC74 divides the carrier by two to get an exact 50 % duty cycle, because the 42 % of the 74HC14 oscillator let the note leak through.

![Ring modulator schematic](docs/schematics/ring_modulator.png)

The texture circuits take the hi-hat idea further. Six oscillators tuned to the 808 ratios are multiplied in pairs by a 74HC86, summed, band-passed between 300 Hz and 1.2 kHz and played through an LM386. One pot tunes all six together.

| Schematic | Oscillators | Result |
|---|---|---|
| `xor_texture_rc.asc` | 74HC14 with Rf and Rc to a shared control voltage | Ratios within 0.8 %, but the duty cycle drifts from 49 % to 78 % on low notes and the sound gets rough |
| `xor_texture_vco.asc` | LM13700 OTA charging the capacitor with ±Iabc | Duty cycle 49.6 to 49.9 % on every note, clean lines in the spectrogram |
| `xor_texture_full.asc` | VCO version plus two slow LFOs, portamento, an amplitude LFO and a stereo right channel | Laid out in build order, every block below the first one is optional |

![XOR texture schematic](docs/schematics/xor_texture_vco.png)

To compare the circuit with the Python texture I measured its frequencies (`measured_frequencies.json`) and played the Python model at exactly those frequencies. `ab_ringmod.py` puts the two one after the other at equal loudness. The spectral centroid came out as 591 Hz for the model and 606 Hz for the circuit.

![Model against circuit](reference/python_sounds/ab_comparison.png)

## Python reference

The scripts in `reference/python_sounds` need NumPy, SciPy and Matplotlib. Each one writes its wav files next to itself.

| Script | What it makes |
|---|---|
| `analog_lead.py` | A model of the breadboard lead written from the circuit values |
| `validate_model.py` | Compares the model with the LTspice lead for four filter settings |
| `song_lead.py` | The lead of the whole song with five filter settings, in seconds instead of hours |
| `chord_textures.py` | FM drones, a set of singing bowls, ring modulation, wind and bells that follow a chord chart |
| `dark_synth.py`, `background_textures.py`, `all_textures.py` | A 32 s piece in A harmonic minor and looping textures for it |
| `ambience.py`, `cathedral.py` | Two slow pieces built from the textures |
| `gothic.py`, `requiem.py` | A chorale prelude style piece and a fugue style piece |
| `ab_ringmod.py`, `ab_plot.py` | The model against circuit comparison above |

The model matches the circuit within 0.5 to 0.9 dB in level and within a few percent in the 2 to 5 kHz band.

![Model validation](reference/python_sounds/validation.png)

## Running the files

Open any `.asc` in LTspice and press Run. The symbol and model files are in the same folder as each schematic, so nothing has to be installed. The block schematics finish in seconds to a few minutes, the hi-hat in about 13 minutes and the whole tracker in a few hours. The `measure_*.py` scripts read the `.raw` file that LTspice leaves behind and draw the plots above. To change the song, edit the pattern in `song.py`, run it, and run the schematic again.

## License

The schematics, models and scripts are released under the Apache License 2.0, like my other LTspice projects.
