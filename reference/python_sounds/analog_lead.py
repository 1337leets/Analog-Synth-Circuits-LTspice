# Digital model of the breadboard analog lead (02_breadboard_tracker), equations taken from the circuit values.
#
#   VCO      falling sawtooth, 1.03 Vpp (74HC14 thresholds 1.61..2.64 V), polyBLEP to reduce aliasing
#   Envelope gate -> PNP -> Ra -> Cz || Rb || Rabc   Cz dZ/dt = (5-Z)/Ra*gate - Z/Rb - (Z-Vabc)+/Rabc
#   VCA      OTA (LM13700)  i = Iabc * tanh(vd / 2VT),  Iabc = (Z-Vabc)+/Rabc,  vd = saw * 1.5k/48.5k
#            load Rl || Cf   Cf dv/dt = i - v/Rl          (lead 4.7k || 2.2n -> 15 kHz)
#   Unfiltered branch  220 ohm + 220 nF (3.3 kHz), one pole
#   Filter envelope    gate (3.3 V) -> 470 -> Cfe -> fenv, discharges into Rdec, the diode clips at -0.6 V, buffer 0..5 V
#   VCF      2 OTA stages, each one  C dv/dt = Iabc_f * tanh((v+ - v-) / 2VT)
#            stage 1  v+ = a*input (6.2k, 560, Rqc dividers), v- = (v1/20k + outf/Rq) / (1/20k + 1/1k + 1/Rq)
#            stage 2  v+ = v1/21, v- = outf/21
#            Iabc_f = (5 - Vabc)/RBASE + (fenvb - Vd - Vabc)+/RENV
#   Blend    lmix = (1-LMIX)*unfiltered + LMIX*filtered  (1k pot, low impedance sources)
#
# Voltages are relative to VMID (2.5 V). The output has the same scale as line_l (volts).
import math
import numpy as np

VT2 = 0.052          # 2*VT, OTA input scale
VABC = 0.56          # LM13700 ABC pin voltage (LTspice measurement)

DEFAULTS = dict(
    # VCO + VCA + envelope (lead values of lead_bass.asc)
    vpp=1.03, rd1=47e3, rd2=1.5e3, ra=1.8e3, rb=150e3, cz=4.7e-6, rabc=22e3, rl=4.7e3, cf=2.2e-9, vsat=0.1,
    # RC of the unfiltered branch
    rs=220.0, cs=220e-9,
    # VCF
    renv=33e3, rbase=330e3, cvcf=1e-9, cfe=2.2e-6, vd=0.55,
    # front panel pots 0..1
    RESO=0.62, DECAY=0.3, LMIX=0.5,
)


def log_pot(x):
    """Resistance curve of an A (log) pot, the same as in the LTspice schematic, x^2.5"""
    return max(x, 0.0) ** 2.5


def from_notes(notes, length, fs):
    """[(start, end, frequency)] -> gate (0/1) and frequency arrays, one value per sample"""
    n = int(length * fs)
    gate = np.zeros(n)
    freq = np.zeros(n)
    f0 = notes[0][2]
    for a, b, f in notes:
        ia, ib = int(a * fs), int(b * fs)
        freq[ia:] = f
        gate[ia:ib] = 1.0
    freq[freq == 0] = f0
    return gate, freq


def lead(gate, freq, fs, **settings):
    """gate, freq are sample arrays (fs). Returns dict(line, outf, lraw, env, fenvb, iabc_f) at fs."""
    p = dict(DEFAULTS, **settings)
    OS = 4                                  # oversampling
    dt = 1.0 / (fs * OS)
    rq = 2.2e3 + 50e3 * log_pot(1 - p['RESO'])
    gq = 1 / rq
    rdec = 4.7e3 + 500e3 * log_pot(p['DECAY'])
    a_in = (1 / 6.2e3 + gq) / (1 / 6.2e3 + 1 / 560 + gq)
    g_nm = 1 / 20e3 + 1 / 1e3 + gq
    k_in = p['rd2'] / (p['rd1'] + p['rd2']) * p['vpp']
    ibase = (5 - VABC) / p['rbase']
    vtop = 5 - p['vsat']
    ra, rb, rabc, cz, rl, cf = p['ra'], p['rb'], p['rabc'], p['cz'], p['rl'], p['cf']
    trc = p['rs'] * p['cs']
    C = p['cvcf']
    cfe = p['cfe']
    renv = p['renv']
    vd = p['vd']
    lmix = p['LMIX']
    th = math.tanh

    n = len(gate)
    o_line = np.zeros(n)
    o_outf = np.zeros(n)
    o_lraw = np.zeros(n)
    o_z = np.zeros(n)
    o_fb = np.zeros(n)
    o_ia = np.zeros(n)
    phase = 0.0
    z = 0.0
    vo = 0.0
    lraw = 0.0
    v1 = 0.0
    v2 = 0.0
    u = 0.0
    fenv = 0.0
    gl = list(gate)
    fl = list(freq)
    for i in range(n):
        g = gl[i]
        df = fl[i] * dt
        for _ in range(OS):
            # VCO, sawtooth -0.5..0.5, polyBLEP
            phase += df
            if phase >= 1.0:
                phase -= 1.0
            s = 0.5 - phase                  # the real VCO has a slow falling ramp and a fast reset (upwards)
            if phase < df:
                t = phase / df
                s += 0.5 * (t + t - t * t - 1.0)
            elif phase > 1.0 - df:
                t = (phase - 1.0) / df
                s += 0.5 * (t * t + t + t + 1.0)
            # VCA envelope
            zi = (z - VABC) / rabc if z > VABC else 0.0
            z += dt / cz * (((vtop - z) / ra if g else 0.0) - z / rb - zi)
            # VCA (OTA) + Rl || Cf
            vo += dt / cf * (zi * th(s * k_in / VT2) - vo / rl)
            # RC of the unfiltered branch
            lraw += dt / trc * (vo - lraw)
            # filter envelope, u = voltage across Cfe (fz - fenv)
            vg = 3.3 * g
            fenv = (vg - u) * rdec / (470 + rdec)
            if fenv < -0.6:
                fenv = -0.6
            u += dt / cfe * (vg - fenv - u) / 470
            fb = fenv if fenv > 0 else 0.0
            ia = ibase + ((fb - vd - VABC) / renv if fb > vd + VABC else 0.0)
            # VCF, two OTA stages + resonance
            nm1 = (v1 / 20e3 + v2 * gq) / g_nm
            v1 += dt / C * ia * th((a_in * vo - nm1) / VT2)
            v2 += dt / C * ia * th((v1 - v2) / 21 / VT2)
        o_line[i] = (1 - lmix) * lraw + lmix * v2
        o_outf[i] = v2
        o_lraw[i] = lraw
        o_z[i] = z
        o_fb[i] = fb
        o_ia[i] = ia
    # subtract the mean in place of the output capacitor (10u / 10k, 1.6 Hz)
    return dict(line=o_line - o_line.mean(), outf=o_outf, lraw=o_lraw, env=o_z, fenvb=o_fb, iabc_f=o_ia)


def write_wav(fn, x, fs, gain=1.0):
    import wave
    y = np.clip(x * gain, -1, 1)
    w = wave.open(fn, 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(fs)
    w.writeframes((y * 32767).astype('<i2').tobytes())
    w.close()
