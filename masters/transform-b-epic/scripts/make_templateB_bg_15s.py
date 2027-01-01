#!/usr/bin/env python3
"""模板B「變身系列」背景音 15 秒版 — 由 v4（電影史詩版）重新對時而來。全部由程式合成（numpy + ffmpeg），不含任何外部音檔。
依岡育：「模板abc 都幫我加入電影的史詩感 然後武器都要有魔法 幫我配一個電影感的音效看看」
保持優雅：無爆炸、無低頻衝擊、無雜訊呼嘯、無金屬碰撞、無人聲歌詞。
  0.0–2.5 日常便服（v3 的柔和底音）
  1.0–3.0 漸強（調性漸強＋弦樂、低銅管、合唱、定音鼓滾奏漸入）
  3.0     閃光：莊嚴優雅的綻放（完整和弦：合唱＋弦樂＋鐘聲，平滑起音）
  3.5–6.0 盔甲成形、史詩動能累積；魔劍約 3.4–4.0 出現，帶水晶般共鳴
  6.1     劍放下：英雄式解決和弦（轉 D 大調）
  6.5–10  備戰：宏大持續的史詩鋪底＋緩慢心跳般的柔和定音鼓起伏，8.5 秒起電影式長淡出
15 秒模板 B：0–3.5 日常穿搭；3.5–10 施法變身（閃光預設 3.8 秒）；10–15 備戰，解決和弦約 10 秒，13.5 秒起長淡出。
內部仍用 v4 的 10 秒時間軸合成，再用分段線性的時間對照表把每個時間點換到 15 秒。
Usage: python3 make_templateB_bg_15s.py [outdir] [--flash 3.8] [--resolution 10.0]
  --flash       閃光秒數（新一集依該集閃光時間調整，建議 3.5–4.0 之後）
  --resolution  劍放下的解決和弦秒數（預設 10.0，即第 3 格開始）
輸出：templateB_bg_15s.wav/.m4a 與六層 stem_*_15s.wav
"""
import numpy as np, subprocess, sys, os, json, wave

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('outdir', nargs='?')
ap.add_argument('--flash', type=float, default=3.8)
ap.add_argument('--resolution', type=float, default=10.0)
ARGS = ap.parse_args()

SR = 48000
D = 15.0
N = int(SR * D)
OUT = ARGS.outdir if ARGS.outdir else os.path.dirname(os.path.abspath(__file__))

# v4 10 秒時間軸 -> 15 秒時間軸（分段線性）
_OLD = [0.0, 2.5, 3.0, 6.1, 7.0, 8.5, 10.0]
_NEW = [0.0, 3.5, ARGS.flash, ARGS.resolution, ARGS.resolution + 0.5, 13.5, 15.0]
assert all(_NEW[i] < _NEW[i + 1] for i in range(len(_NEW) - 1)), '時間點順序不對：需要 3.5 < flash < resolution < 13.0'
def mt(t):
    return float(np.interp(t, _OLD, _NEW))
def mr(a, b):
    """durations: scale by the local slope"""
    return mt(b) - mt(a)
rng = np.random.default_rng(20270101)
T = np.arange(N) / SR

# ---------------- helpers ----------------
def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def ramp(t0, t1, curve=1.0):
    """0 before t0, 1 after t1"""
    return smooth((T - t0) / (t1 - t0)) ** curve

def fftfilt(x, fn):
    F = np.fft.rfft(x, axis=-1); f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    return np.fft.irfft(F * fn(f), n=x.shape[-1], axis=-1)

def lp(x, fc, order=4): return fftfilt(x, lambda f: 1 / np.sqrt(1 + (f / fc) ** (2 * order)))
def hp(x, fc, order=4): return fftfilt(x, lambda f: 1 / np.sqrt(1 + (np.maximum(fc, 1e-3) / np.maximum(f, 1e-3)) ** (2 * order)))

def sweep_bp(n, f_of_k, q=1.5, seed=None):
    """noise through a time-varying band-pass (overlap-add STFT)"""
    r = np.random.default_rng(seed) if seed is not None else rng
    x = r.standard_normal(n + 4096); out = np.zeros(n + 4096)
    L = 2048; hop = 512; win = np.hanning(L)
    fr = np.fft.rfftfreq(L, 1 / SR)
    for k in range(0, n, hop):
        seg = x[k:k + L] * win
        fc = f_of_k(k / SR); bw = fc / q
        H = np.exp(-0.5 * ((fr - fc) / bw) ** 2)
        out[k:k + L] += np.fft.irfft(np.fft.rfft(seg) * H) * win
    out = out[:n]
    return out / (np.abs(out).max() + 1e-12)

def stereo_noise(n, seed):
    r = np.random.default_rng(seed)
    return np.stack([r.standard_normal(n), r.standard_normal(n)])

def pan_gains(p):
    return np.sqrt(0.5 * (1 - p)), np.sqrt(0.5 * (1 + p))

def place(buf, start, sig, pan=0.0):
    """sig: mono -> panned; or (2,n)"""
    i = int(round(start * SR))
    if i >= N: return
    if sig.ndim == 1:
        gl, gr = pan_gains(pan); s = np.stack([sig * gl, sig * gr])
    else:
        s = sig
    if i < 0: s = s[:, -i:]; i = 0
    j = min(N, i + s.shape[1]); buf[:, i:j] += s[:, :j - i]

def ad(n, att, dec):
    e = np.ones(n); a = max(1, int(att * SR)); a = min(a, n)
    e[:a] = np.linspace(0, 1, a) ** 1.5
    e[a:] = np.exp(-np.arange(n - a) / (dec * SR))
    return e

def bell(f, dur, att=0.004, dec=0.25, partials=((1, 1.0), (2.76, 0.25), (5.4, 0.08))):
    n = int(dur * SR); t = np.arange(n) / SR
    s = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t / (dec / (1 + 0.6 * (m - 1)))) for m, a in partials)
    a = max(1, int(att * SR)); s[:a] *= np.linspace(0, 1, a)
    return s

def pad(freqs, amps, detune=0.004, seed=1):
    """soft detuned sine/triangle-ish pad, stereo (decorrelated detune)"""
    r = np.random.default_rng(seed); out = np.zeros((2, N))
    for ch in range(2):
        for f, a in zip(freqs, amps):
            for d in (-1, 1):
                ff = f * (1 + d * detune * (1 + 0.3 * r.random()))
                ph = r.uniform(0, 2 * np.pi)
                out[ch] += a * (np.sin(2 * np.pi * ff * T + ph) + 0.18 * np.sin(2 * np.pi * 2 * ff * T + ph) + 0.05 * np.sin(2 * np.pi * 3 * ff * T + ph))
    return out / (np.abs(out).max() + 1e-12)

def reverb(x, decay=2.2, wet=0.3, seed=5, pre=0.02):
    """synthetic stereo reverb: exponentially decaying decorrelated noise IR"""
    r = np.random.default_rng(seed); L = int(decay * 1.2 * SR)
    t = np.arange(L) / SR
    ir = np.stack([r.standard_normal(L), r.standard_normal(L)]) * np.exp(-6.9 * t / decay)
    ir = lp(ir, 7000, 2); ir[:, :int(pre * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(axis=1, keepdims=True))
    n = x.shape[1] + L
    nfft = 1 << int(np.ceil(np.log2(n)))
    y = np.stack([np.fft.irfft(np.fft.rfft(x[c], nfft) * np.fft.rfft(ir[c], nfft))[:x.shape[1]] for c in range(2)])
    y /= (np.abs(y).max() + 1e-12) / (np.abs(x).max() + 1e-12)
    return x * (1 - wet) + y * wet


def stereo_image(x, width=0.45, mono_below=160.0):
    m = (x[0] + x[1]) / 2; sd = (x[0] - x[1]) / 2
    sd_low = lp(sd, mono_below, 4); sd_high = sd - sd_low
    sd = sd_high * width
    return np.stack([m + sd, m - sd])

def limit(x, ceiling_db=-2.2, lookahead=0.005, release=0.12):
    """lookahead peak limiter; returns limited signal and the gain curve"""
    c = 10 ** (ceiling_db / 20)
    a = np.abs(x).max(axis=0)
    la = int(lookahead * SR)
    need = np.minimum(1.0, c / np.maximum(a, 1e-9))
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate([need, np.ones(la)])
    g = sliding_window_view(pad, la + 1).min(axis=1)
    k = np.hanning(la * 2 + 1); k /= k.sum()
    g = np.convolve(np.concatenate([np.full(la, g[0]), g, np.full(la, g[-1])]), k, 'same')[la:-la]
    out = np.empty_like(g); cur = 1.0; rel = np.exp(-1 / (release * SR))
    for i in range(len(g)):
        cur = g[i] if g[i] < cur else g[i] + (cur - g[i]) * rel
        out[i] = cur
    return x * out, out

def rms(x): return np.sqrt(np.mean(x ** 2)) + 1e-12
def norm_to(x, dbfs): return x * (10 ** (dbfs / 20) / rms(x))

# ================= v4 helpers: orchestral-style synthesis =================
def bow(f, seed, nh=14, vib_rate=5.2, vib_depth=0.004, bright=1.0):
    """bowed-string-like tone: harmonic series with 1/n rolloff, slow vibrato, slight ensemble drift"""
    r = np.random.default_rng(seed)
    drift = 1 + r.uniform(-0.0025, 0.0025)
    vib = 1 + vib_depth * np.sin(2 * np.pi * (vib_rate + r.uniform(-0.4, 0.4)) * T + r.uniform(0, 6.28))
    ph = 2 * np.pi * np.cumsum(f * drift * vib) / SR + r.uniform(0, 6.28)
    s = np.zeros(N)
    for h in range(1, nh + 1):
        if f * h > 9000: break
        s += np.sin(h * ph + r.uniform(0, 0.3)) / h ** (1.0 / bright)
    return s

def strings(notes, seed=200, width=1.0):
    """wide string ensemble: each note played by several detuned players, spread across the stereo field"""
    out = np.zeros((2, N)); r = np.random.default_rng(seed)
    for k, (f, a) in enumerate(notes):
        for p in range(3):
            v = bow(f * (1 + (p - 1) * 0.0035), seed * 10 + k * 3 + p)
            pan = np.clip((-0.7 + 0.7 * p) * width + r.uniform(-0.1, 0.1), -1, 1)
            gl, gr = pan_gains(pan)
            out[0] += a * v * gl; out[1] += a * v * gr
    return out / (np.abs(out).max() + 1e-12)

def brass(notes, seed=300):
    """low brass-like sustained tone: warm harmonics, slightly rounded"""
    out = np.zeros((2, N)); r = np.random.default_rng(seed)
    for k, (f, a) in enumerate(notes):
        for ch in range(2):
            ph = 2 * np.pi * f * (1 + 0.0012 * ch) * T + r.uniform(0, 6.28)
            v = sum(np.sin(h * ph) / h ** 1.35 for h in range(1, 9))
            out[ch] += a * v
    out = lp(out, 1600, 2)
    return out / (np.abs(out).max() + 1e-12)

def choir_ah(notes, seed=400):
    """wordless choir-like 'ah' pad: harmonic source through fixed 'ah' formants (no words)"""
    r = np.random.default_rng(seed); out = np.zeros((2, N))
    formants = [(700, 110, 1.0), (1220, 130, 0.55), (2600, 180, 0.22), (3300, 220, 0.08)]
    for k, (f, a) in enumerate(notes):
        for p in range(3):
            vib = 1 + 0.006 * np.sin(2 * np.pi * (5.0 + 0.3 * p) * T + r.uniform(0, 6.28))
            drift = 1 + (p - 1) * 0.004
            ph = 2 * np.pi * np.cumsum(f * drift * vib) / SR + r.uniform(0, 6.28)
            v = np.zeros(N)
            for h in range(1, int(5000 / f) + 1):
                fh = f * h
                g = sum(ga * np.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw, ga in formants) + 0.03 / h
                v += g * np.sin(h * ph) / h ** 0.5
            pan = -0.6 + 0.6 * p
            gl, gr = pan_gains(pan)
            out[0] += a * v * gl; out[1] += a * v * gr
    return out / (np.abs(out).max() + 1e-12)

def timp_stroke(f, dur=0.9, att=0.03):
    """soft timpani stroke: tuned membrane modes, gentle attack (not an explosive hit)"""
    n = int(dur * SR); t = np.arange(n) / SR
    modes = [(1.0, 1.0, 0.55), (1.50, 0.55, 0.40), (1.98, 0.35, 0.30), (2.44, 0.2, 0.22), (2.0, 0.25, 0.5)]
    s = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t / d) for m, a, d in modes)
    a = int(att * SR); s[:a] *= smooth(np.linspace(0, 1, a))
    return s

def timp_roll(buf, t0, t1, f, amp0, amp1, rate0=11.0, rate1=15.0, pan=0.0):
    """timpani roll that swells from amp0 to amp1 between t0 and t1"""
    t = t0
    while t < t1:
        u = (t - t0) / max(1e-6, t1 - t0)
        amp = amp0 + (amp1 - amp0) * smooth(u)
        rate = rate0 + (rate1 - rate0) * u
        s = timp_stroke(f) * amp * rng.uniform(0.85, 1.0)
        gl, gr = pan_gains(pan)
        place(buf, t, np.stack([s * gl, s * gr]) * 1.414)
        t += 1.0 / rate * rng.uniform(0.92, 1.08)

def seg_env(points):
    """piecewise smooth envelope from (time, level) points"""
    ts = [p[0] for p in points]; ls = [p[1] for p in points]
    e = np.interp(T, ts, ls)
    # smooth by short moving average
    k = int(0.08 * SR); ker = np.hanning(k); ker /= ker.sum()
    return np.convolve(np.concatenate([np.full(k, e[0]), e, np.full(k, e[-1])]), ker, 'same')[k:-k]

# key frequencies
D1, A1, D2, F2, A2, Bb1 = 36.71, 55.00, 73.42, 87.31, 110.00, 58.27
D3, F3, Fs3, A3, D4, F4, Fs4, A4 = 146.83, 174.61, 185.00, 220.00, 293.66, 349.23, 369.99, 440.00
D5, Fs5, A5, E5 = 587.33, 739.99, 880.00, 659.25

# ================= stem 1: daily / ambient (from v3, intimate) =================
s1 = np.zeros((2, N))
p1 = pad([D2, A2, D3, F3], [1.0, 0.7, 0.55, 0.35], seed=11)
p1 = lp(p1, 1400, 2)
breath = 0.85 + 0.15 * np.sin(2 * np.pi * 0.18 * T)
air = stereo_noise(N, 21); air = lp(hp(air, 250, 2), 2500, 2)
air = air / np.abs(air).max() * (0.7 + 0.3 * np.sin(2 * np.pi * 0.11 * T + 1.0))
orb = np.zeros((2, N))
for k, (f, a) in enumerate([(587.33, 0.5), (880.0, 0.35), (1174.7, 0.25), (1760.0, 0.12)]):
    for ch in range(2):
        trem = 0.6 + 0.4 * np.sin(2 * np.pi * (0.35 + 0.13 * k) * T + k + ch * 1.3)
        orb[ch] += a * np.sin(2 * np.pi * f * (1 + 0.0015 * ch) * T + k) * trem
orb /= np.abs(orb).max()
env1 = ramp(0.0, 0.12)
env1 *= 1 - 0.35 * ramp(mt(3.0), mt(4.5))      # step back as the orchestra blooms
env1 *= 1 - 0.2 * ramp(mt(6.0), mt(7.0))
s1 += p1 * breath * env1 * 0.55
s1 += air * env1 * 0.08
s1 += orb * env1 * (0.22 + 0.18 * ramp(mt(0.6), mt(1.5)) + 0.12 * ramp(mt(1.5), mt(3.0)))
s1 = norm_to(s1, -18.0)

# ================= stem 2: orchestral swell (strings + low brass) =================
s2 = np.zeros((2, N))
# rising swell 1.0 -> 3.0 grown from the daily bed: soft v3 tonal rise + low strings entering
rise = np.zeros((2, N))
rise_parts = [(D3, 0.55, mt(1.00), mt(2.60)), (F3, 0.40, mt(1.15), mt(2.65)), (A3, 0.50, mt(1.30), mt(2.70)), (D4, 0.45, mt(1.50), mt(2.75)),
              (F4, 0.32, mt(1.70), mt(2.80)), (A4, 0.36, mt(1.90), mt(2.85)), (D5, 0.30, mt(2.10), mt(2.90)), (A5, 0.20, mt(2.30), mt(2.95))]
for k, (f, a, t0, t1) in enumerate(rise_parts):
    e = ramp(t0, t1, 1.3) * (1 - ramp(mt(3.0), mt(3.8)))
    for ch in range(2):
        trem = 0.75 + 0.25 * np.sin(2 * np.pi * (0.35 + 0.11 * k) * T + k + ch * 1.3)
        ff = f * (1 + 0.0015 * ch)
        rise[ch] += a * (np.sin(2 * np.pi * ff * T + k) + 0.18 * np.sin(2 * np.pi * 2 * ff * T + k)) * trem * e
rise /= np.abs(rise).max() + 1e-12
s2 += rise * 0.30
str_low = strings([(D2, 0.8), (A2, 0.7), (D3, 0.6), (F3, 0.45)], seed=201)
str_high = strings([(A3, 0.6), (D4, 0.6), (F4, 0.45), (A4, 0.5), (D5, 0.35)], seed=202)
# D major colour for the heroic resolution from 6.1 (F# instead of F)
str_major = strings([(D2, 0.6), (A2, 0.6), (D3, 0.6), (Fs3, 0.5), (A3, 0.5), (D4, 0.5), (Fs4, 0.4), (A4, 0.4)], seed=203)
mres = ramp(mt(6.0), mt(6.5))
env_str = seg_env([(mt(0), 0), (mt(1.0), 0), (mt(2.0), 0.18), (mt(2.9), 0.42), (mt(3.0), 0.45), (mt(3.6), 0.85), (mt(4.5), 0.75),
                   (mt(5.5), 0.85), (mt(6.0), 0.95), (mt(6.6), 1.0), (mt(8.8), 1.0), (mt(10), 1.0)])
s2 += str_low * env_str * (1 - 0.6 * mres) * 0.55
s2 += str_high * env_str * ramp(mt(2.2), mt(3.6)) * (1 - mres) * 0.40
s2 += str_major * env_str * mres * 0.60
br = brass([(D1, 0.9), (D2, 0.8), (A1, 0.5)], seed=301)
br_major = brass([(D1, 0.9), (D2, 0.7), (A1, 0.45), (Fs3 / 2, 0.25)], seed=302)
env_br = seg_env([(mt(0), 0), (mt(1.6), 0), (mt(2.9), 0.35), (mt(3.6), 0.8), (mt(4.5), 0.7), (mt(5.8), 0.85), (mt(6.6), 1.0), (mt(10), 1.0)])
s2 += br * env_br * (1 - mres) * 0.45
s2 += br_major * env_br * mres * 0.45
s2 = reverb(s2, decay=2.4, wet=0.22, seed=210)
s2 = norm_to(s2, -17.0)

# ================= stem 3: choir ("ah" formant pad) =================
s3 = np.zeros((2, N))
ch_min = choir_ah([(D3, 0.7), (F3, 0.55), (A3, 0.6), (D4, 0.5), (A4, 0.35)], seed=401)
ch_maj = choir_ah([(D3, 0.6), (Fs3, 0.55), (A3, 0.6), (D4, 0.5), (Fs4, 0.35), (A4, 0.3)], seed=402)
env_ch = seg_env([(mt(0), 0), (mt(1.4), 0), (mt(2.6), 0.22), (mt(2.95), 0.35), (mt(3.7), 0.9), (mt(4.6), 0.75), (mt(5.6), 0.85),
                  (mt(6.1), 0.95), (mt(6.8), 1.0), (mt(8.8), 1.0), (mt(10), 1.0)])
s3 += ch_min * env_ch * (1 - mres) * 0.6
s3 += ch_maj * env_ch * mres * 0.65
s3 = reverb(s3, decay=3.0, wet=0.32, seed=410)
s3 = hp(s3, 120, 2)
s3 = norm_to(s3, -19.0)

# ================= stem 4: timpani rolls / swells =================
s4 = np.zeros((2, N))
timp_roll(s4, mt(1.8), mt(3.0), D2, 0.05, 0.35, 10, 14)                  # rising roll into the flash
timp_roll(s4, mt(3.0), mt(3.7), D2, 0.40, 0.55, 14, 15)                  # bloom swell (roll, no hit)
timp_roll(s4, mt(4.2), mt(6.0), A1 * 2, 0.25, 0.55, 12, 15)              # momentum while armor forms
timp_roll(s4, mt(6.0), mt(6.6), D2, 0.55, 0.65, 15, 15)                  # into the resolution
# ready stance: slow heartbeat-like soft swells (roll swells, ~ every 1.1 s)
for tb in [mt(6.9), mt(8.0), mt(9.1), mt(9.1) + 1.1]:   # 15 秒版備戰段較長，多一次心跳
    timp_roll(s4, tb, tb + 0.35, D2, 0.15, 0.5, 13, 14)
    timp_roll(s4, tb + 0.42, tb + 0.62, D2, 0.12, 0.32, 13, 13)
s4 = lp(s4, 900, 2)
s4 = reverb(s4, decay=2.2, wet=0.25, seed=510)
s4 = norm_to(s4, -21.0)

# ================= stem 5: sword magic =================
s5 = np.zeros((2, N))
# crystalline resonant hum/ring: inharmonic glassy partials with slow beating shimmer
sword = np.zeros((2, N))
for k, (f, a) in enumerate([(1174.7, 0.6), (1760.0, 0.45), (2349.3, 0.35), (3150.0, 0.22), (4186.0, 0.15), (4698.6, 0.10)]):
    for ch in range(2):
        beat = 0.65 + 0.35 * np.sin(2 * np.pi * (0.7 + 0.23 * k) * T + k * 1.7 + ch * 1.1)
        sword[ch] += a * np.sin(2 * np.pi * f * (1 + 0.0009 * (ch * 2 - 1) + 0.0004 * k) * T + k) * beat
sword /= np.abs(sword).max() + 1e-12
# appears as the sword forms (~3.4-4.0), sustains softly through the ready stance
env_sw = ramp(mt(3.4), mt(4.0), 1.2) * (0.75 + 0.25 * ramp(mt(6.0), mt(6.6)))
s5 += sword * env_sw * 0.5
# gentle swishes made of shimmer (tonal, not noise): follow sword movement
def shimmer_swish(buf, t0, dur, amp, pan_from, pan_to, base=2093.0):
    n = int(dur * SR); tt = np.arange(n) / SR; u = tt / dur
    env = np.sin(np.pi * u) ** 1.6
    sig = np.zeros((2, n))
    pans = pan_from + (pan_to - pan_from) * u
    for k, m in enumerate([1.0, 1.5, 2.0, 2.67, 3.0]):
        tone = np.sin(2 * np.pi * base * m * tt + k) * (0.6 ** k) * (0.7 + 0.3 * np.sin(2 * np.pi * (6 + k) * tt))
        gl = np.sqrt(0.5 * (1 - pans)); gr = np.sqrt(0.5 * (1 + pans))
        sig[0] += tone * gl; sig[1] += tone * gr
    # a few crystalline glints along the motion
    place(buf, t0, sig * env * amp)
    for k in range(5):
        st = t0 + dur * (0.15 + 0.7 * k / 4)
        g = bell(base * rng.choice([1.0, 1.5, 2.0]), 0.8, att=0.02, dec=0.22, partials=((1, 1.0), (2.76, 0.2)))
        place(buf, st, g * amp * 0.25, pan=pan_from + (pan_to - pan_from) * (0.15 + 0.7 * k / 4))
shimmer_swish(s5, mt(3.55), 0.9, 0.22, -0.5, 0.4, 2349.3)    # sword raised / forming
shimmer_swish(s5, mt(5.05), 1.0, 0.26, 0.5, -0.4, 2093.0)    # sword lowering begins (~5.0-6.0)
s5 = reverb(s5, decay=2.2, wet=0.30, seed=610)
s5 = hp(s5, 400, 2)
s5 = norm_to(s5, -22.0)

# ================= stem 6: bells =================
s6 = np.zeros((2, N))
def soft_chime(f, dur, att, dec):
    return bell(f, dur, att=att, dec=dec, partials=((1, 1.0), (2.0, 0.18), (3.0, 0.04)))
# sparse glints leading into the flash (from v2/v3 rise)
for st, f, a, pn in [(mt(1.60), 1174.7, 0.035, -0.3), (mt(1.95), 1396.9, 0.035, 0.35), (mt(2.25), 1760.0, 0.04, -0.4),
                    (mt(2.50), 2093.0, 0.045, 0.3), (mt(2.72), 2349.3, 0.05, -0.2), (mt(2.88), 2793.8, 0.05, 0.25)]:
    place(s6, st, soft_chime(f, 1.2, 0.03, 0.35) * a, pan=pn)
# 3.0 s majestic elegant bloom: rolled full bell chord (D F A D), smooth attack
for k, f in enumerate([D4, F4, A4, D5, A5]):
    place(s6, mt(3.0) + 0.10 * k, soft_chime(f, 3.6, 0.40, 1.1) * 0.12, pan=-0.5 + 0.25 * k)
for k in range(12):
    st = mt(3.2 + rng.uniform(0.0, 1.4)); f = rng.choice([1760.0, 2093.0, 2349.3, 2793.8, 3520.0])
    place(s6, st, soft_chime(f, 1.2, 0.04, 0.3) * rng.uniform(0.02, 0.035), pan=rng.uniform(-0.7, 0.7))
# 6.1 s heroic resolution: big elegant D major bell chord (D F# A)
for k, f in enumerate([D4, Fs4, A4, D5, Fs5, A5]):
    place(s6, mt(6.1) + 0.08 * k, soft_chime(f, 3.8, 0.45, 1.3) * 0.11, pan=-0.6 + 0.24 * k)
s6 = reverb(s6, decay=2.8, wet=0.32, seed=710)
s6 = hp(s6, 200, 2)
s6 = norm_to(s6, -20.0)

# ================= mix, edges, loudness =================
stems = {"stem_1_daily_ambient": s1, "stem_2_orchestral_swell": s2, "stem_3_choir": s3,
         "stem_4_timpani": s4, "stem_5_sword_magic": s5, "stem_6_bells": s6}
fi = int(0.03 * SR)
fo = int(1.5 * SR); fade = np.cos(np.linspace(0, np.pi / 2, fo)) ** 1.5   # long cinematic fade from 8.5 s
for k in stems:
    stems[k] = stems[k].copy()
    stems[k][:, :fi] *= smooth(np.linspace(0, 1, fi)); stems[k][:, -fo:] *= fade
    stems[k] = stereo_image(hp(stems[k], 25, 2), width=0.6, mono_below=160.0)
mix = sum(stems.values())

def write_wav(path, x):
    raw = np.clip(x.T, -1, 1).astype('<f4').tobytes()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', 'pcm_s24le', path], input=raw, check=True)

def measure(path):
    p = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    s = p[p.rfind('Summary:'):]
    I = float(s.split('I:')[1].split('LUFS')[0]); tp = float(s.split('Peak:')[1].split('dBFS')[0])
    lra = float(s.split('LRA:')[1].split('LU')[0])
    return I, tp, lra

tmp = os.path.join(OUT, '_premix_v4.wav')
write_wav(tmp, mix)
I, tp, lra = measure(tmp)
g = 10 ** ((-14.0 - I) / 20)
mix *= g
for k in stems: stems[k] *= g
write_wav(tmp, mix)
I, tp, lra = measure(tmp)
gr_db = 0.0
for it in range(4):
    if tp <= -1.3: break
    lim, curve = limit(mix, ceiling_db=-2.0 - 0.3 * it)
    mix = lim
    for k in stems: stems[k] = stems[k] * curve
    write_wav(tmp, mix)
    I, tp, lra = measure(tmp)
    g2 = 10 ** ((-14.0 - I) / 20)
    mix *= g2
    for k in stems: stems[k] *= g2
    write_wav(tmp, mix)
    I, tp, lra = measure(tmp)
    gr_db = float(20 * np.log10(curve.min()))
print(json.dumps({"I": I, "TP": tp, "LRA": lra, "limiter_max_gr_db": gr_db}))
final = os.path.join(OUT, 'templateB_bg_15s.wav')
write_wav(final, mix)
for k, v in stems.items(): write_wav(os.path.join(OUT, k + '_15s.wav'), v)
os.remove(tmp)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', final, '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', os.path.join(OUT, 'templateB_bg_15s.m4a')], check=True)
print('done')
