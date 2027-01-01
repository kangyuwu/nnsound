#!/usr/bin/env python3
"""重建模板 A 音效母本 treant-v7-6to20（古樹王 v7 的 6–20 秒，不含結尾刀劍碰撞音）。

先照古樹王 v7 的做法重建完整 25 秒的三層與混音前版本，再取 6.000–20.000 秒（14 秒），
頭尾各加 10 ms 淡入淡出避免爆音。

輸入（放在 --src 資料夾，預設 ./src）：
  aurora_source.wav        極光長髮巨獸影片的原聲（20.07 秒，立體聲 48k）
  treant_native.wav        古樹王三段影片接起來的原聲（25 秒）
  rumble_bed_raw.wav       低頻轟鳴底：seg1_a 原聲 0.5–8.2 秒低通 260Hz，正放＋倒放交叉 1.5 秒串接
輸出（--out，預設 ./out）：
  master_6to20_premix.wav  6–20 秒的混音前版本（母本本身以 treant_v7_6to20_master.wav 為準）
  stem_1_native.wav        第 1 層：古樹王原聲（咆哮尾段，10 秒後接原聲尾段的來回延續），6–20 秒
  stem_2_rumble_bed.wav    第 2 層：低頻轟鳴底，6–20 秒
  stem_3_aurora_bed.wav    第 3 層：極光背景底（延長＋音量曲線），6–20 秒
  full/                    完整 25 秒的中間結果（對照用）
需要 numpy 和 ffmpeg。
"""
import argparse, os, wave
import numpy as np

SR = 48000
N = 25 * SR

def load(p):
    import subprocess
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '2', '-ar', '48000', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)

def save(p, x):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    w = wave.open(p, 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm.tobytes()); w.close()

def fit(x):
    y = np.zeros((N, 2)); m = min(N, len(x)); y[:m] = x[:m]; return y

def xfade_chain(pieces, xf_s):
    xf = int(xf_s * SR)
    ext = pieces[0].copy()
    for p in pieces[1:]:
        t = np.linspace(0, 1, xf)[:, None]
        ext = np.concatenate([ext[:-xf], ext[-xf:] * np.cos(t * np.pi / 2) + p[:xf] * np.sin(t * np.pi / 2), p[xf:]])
    return ext

def aurora_bed(A):
    # 原作法：極光原聲後面接自己的倒放，3 秒等功率交叉淡化
    R = A[::-1].copy()
    end = len(A)
    Ap = np.concatenate([A, np.zeros((int(3.0 * SR), 2))])
    xf = int(3.0 * SR); j0 = end - xf // 2
    ext = np.zeros((N + xf, 2))
    ext[:j0] = Ap[:j0]
    t = np.linspace(0, 1, xf)[:, None]
    ext[j0:j0 + xf] = Ap[j0:j0 + xf] * np.cos(t * np.pi / 2) + R[:xf] * np.sin(t * np.pi / 2)
    ext[j0 + xf:N] = R[xf:xf + N - (j0 + xf)]
    ext = ext[:N]
    tt = np.arange(N) / SR
    pts_t = [0, 5.5, 6.5, 9.0, 10.0, 11.0, 13.0, 13.8, 16.8, 18.0, 19.5, 21.0, 23.6, 25.0]
    pts_g = [8.5, 8.5, 9.7, 9.7, 8.5, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, -2.0, -2.0, -2.0]
    g = np.interp(tt, pts_t, pts_g)
    fade = np.ones(N); k = int(1.0 * SR); fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    bg = ext * 10 ** (g[:, None] / 20) * fade[:, None] * 10 ** (-1.5 / 20)
    # v3 對極光底再加的音量曲線
    g_t = [0,5.25,5.5,5.75,6.0,6.25,6.5,9.0,9.25,9.5,9.75,10.0,10.5,11.0,12.0,13.0,13.5,14.5,17.0,17.5,18.0,18.5,19.0,20.0,20.5,21.0,25.0]
    g_v = [.841,.841,.829,.801,.769,.747,.733,.733,.744,.774,.76,.754,.946,1.0,.99,1.03,1.07,.944,.915,.885,.905,.955,1.0,1.1,1.19,1.259,1.259]
    return bg * np.interp(tt, g_t, g_v)[:, None]

def native_layer(nat):
    # 10 秒後改用第 1 段原聲尾段 6.60–9.95 秒，正放／倒放來回接（1 秒交叉），補滿到 25 秒
    s0, s1 = 6.60, 9.95
    src = nat[int(s0 * SR):int(s1 * SR)]
    pieces = [src] + [src[::-1].copy(), src] * 4
    ext = xfade_chain(pieces, 1.0)
    cont = np.zeros((N, 2))
    off = int(round(s0 * SR))
    seg = ext[:N - off]
    cont[off:off + len(seg)] = seg
    tt = np.arange(N) / SR
    w = np.clip((tt - 9.90) / 0.10, 0, 1)[:, None]
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return nat * (1 - w) + cont * w

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='src')
    ap.add_argument('--out', default='out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    aur = aurora_bed(load(os.path.join(a.src, 'aurora_source.wav')))
    nat = native_layer(fit(load(os.path.join(a.src, 'treant_native.wav'))))
    bed = fit(load(os.path.join(a.src, 'rumble_bed_raw.wav')))
    pre = nat + bed + aur
    # 原成品在 9.95 秒前後有幾毫秒的剪接位移，這裡照原樣保留
    idx = np.arange(N)
    out = np.zeros_like(pre)
    for lag, sel in ((-95, idx < int(9.95 * SR)), (-239, idx >= int(9.95 * SR))):
        src = idx + lag
        ok = sel & (src >= 0) & (src < N)
        out[ok] = pre[src[ok]]
    full = os.path.join(a.out, 'full')
    os.makedirs(full, exist_ok=True)
    save(os.path.join(full, 'stem_1_native.wav'), nat)
    save(os.path.join(full, 'stem_2_rumble_bed.wav'), bed)
    save(os.path.join(full, 'stem_3_aurora_bed.wav'), aur)
    save(os.path.join(full, 'premix.wav'), out)
    # 取 6–20 秒，頭尾 10 ms 淡入淡出
    def cut(x):
        y = x[6 * SR:20 * SR].copy()
        k = int(0.01 * SR)
        ramp = np.linspace(0, 1, k)[:, None]
        y[:k] *= ramp
        y[-k:] *= ramp[::-1]
        return y
    save(os.path.join(a.out, 'stem_1_native.wav'), cut(nat))
    save(os.path.join(a.out, 'stem_2_rumble_bed.wav'), cut(bed))
    save(os.path.join(a.out, 'stem_3_aurora_bed.wav'), cut(aur))
    save(os.path.join(a.out, 'master_6to20_premix.wav'), cut(out))

if __name__ == '__main__':
    main()
