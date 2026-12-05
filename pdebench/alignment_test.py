import sys
import numpy as np
import h5py
import torch
import torch.nn.functional as F


def bicubic_up(lr_h, target=(128, 128)):
    t = torch.from_numpy(np.ascontiguousarray(lr_h, dtype=np.float32))[None, None]
    up = F.interpolate(t, size=target, mode="bicubic", align_corners=False)
    return up[0, 0].numpy()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/2D_rdb_NA_NA_.h5"
    R = 2.5

    with h5py.File(path, "r") as f:
        keys = sorted(f.keys())[:10]
        print(f"Testing with {len(keys)} sims × 5 frames = {len(keys)*5} samples\n")

        mse_shift = {s: [] for s in (-2, -1, 0, 1, 2)}
        mse_alt = []

        for key in keys:
            data = f[key]["data"][:]   # [21,128,128,3]
            for t in (0, 5, 10, 15, 20):
                hr = data[t, :, :, 0].astype(np.float32)

                lr = hr[::4, ::4]
                bic = bicubic_up(lr)
                for s in mse_shift:
                    pred = np.roll(bic, (s, s), axis=(0, 1))
                    mse_shift[s].append(float(((hr - pred) ** 2).mean()))

                bic_alt = bicubic_up(hr[2::4, 2::4])
                mse_alt.append(float(((hr - bic_alt) ** 2).mean()))

    print("===== (1) bicubic roll test (shift = translation in px along both axes) =====")
    base_mse = float(np.mean(mse_shift[0]))
    best_s, best_p = 0, 10.0 * np.log10(R ** 2 / base_mse)
    for s in sorted(mse_shift):
        m = float(np.mean(mse_shift[s]))
        p = 10.0 * np.log10(R ** 2 / m)
        d = 10.0 * np.log10(base_mse / m)
        tag = " <- best" if p > best_p else ""
        if p > best_p:
            best_s, best_p = s, p
        print(f"  shift={s:+d}: PSNR={p:.2f} dB (Δ vs shift=0: {d:+.2f} dB){tag}")

    m_alt = float(np.mean(mse_alt))
    p_alt = 10.0 * np.log10(R ** 2 / m_alt)
    print(f"\n===== (2) hr[2::4] variant =====")
    print(f"  PSNR={p_alt:.2f} dB (Δ vs standard shift=0: {10.0*np.log10(base_mse/m_alt):+.2f} dB)")

    print("\n===== Verdict =====")
    gain = 10.0 * np.log10(base_mse / float(np.mean(mse_shift[best_s])))
    if gain > 0.5 or 10.0 * np.log10(base_mse / m_alt) > 0.5:
        print(f"WARNING: best shift={best_s:+d} (Δ=+{gain:.2f} dB) or the hr[2::4] variant improves by > 0.5 dB")
        print("   → confound exists! Decide before retraining: change the LR sampling (hr[2::4]) or explicitly report that bicubic is penalized by the shift.")
    else:
        print(f"OK: all shifts have Δ <= 0.5 dB (best shift={best_s:+d}, Δ=+{gain:.2f} dB) → confound is negligible.")


if __name__ == "__main__":
    main()
