import subprocess
import sys
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent

MODELS = ["srcnn", "miniunet", "unet2d", "unet2d_w"]

BASE_MODELS = {
    "srcnn": "outputs_srcnn",
    "miniunet": "outputs_miniunet",
    "unet2d": "outputs_unet2d",
    "unet2d_w": "outputs_unet2d_wide",
}

CKPTS = []
for suffix in BASE_MODELS.values():
    CKPTS.append(f"ab_base/{suffix}")
for exp in ["noise005", "noise010", "noise020", "extrap", "temphead", "temptail", "mixed"]:
    for m in MODELS:
        CKPTS.append(f"ab_{exp}/ab_{exp}_{m}")

EXPERIMENTS = []
for exp in ["ab_base"] + [f"ab_{e}" for e in ["noise005", "noise010", "noise020", "extrap", "temphead", "temptail", "mixed"]]:
    outs = [c for c in CKPTS if c.startswith(exp + "/")]
    if outs:
        EXPERIMENTS.append((exp, outs))


def main():
    ok, fail = 0, 0
    for exp, outs in EXPERIMENTS:
        first = outs[0]
        print(f"\n=== eval_only (with baselines): {first} ===")
        r = subprocess.run(
            [sys.executable, "train_unet_v2.py", "--eval_only",
             "--data_path", "data/2D_rdb_NA_NA_.h5", "--out_dir", first],
            cwd=str(BASE),
        )
        if r.returncode != 0:
            print(f"[WARN] failed: {first}")
            fail += 1
            continue
        ok += 1
        with open(BASE / first / "baselines.json", "r", encoding="utf-8") as f:
            shared = json.load(f).get("baselines")
        for out in outs[1:]:
            print(f"\n=== eval_only (skip baselines): {out} ===")
            r = subprocess.run(
                [sys.executable, "train_unet_v2.py", "--eval_only", "--skip_baselines",
                 "--data_path", "data/2D_rdb_NA_NA_.h5", "--out_dir", out],
                cwd=str(BASE),
            )
            if r.returncode != 0:
                print(f"[WARN] failed: {out}")
                fail += 1
                continue
            ok += 1
            with open(BASE / out / "baselines.json", "r", encoding="utf-8") as f:
                bj = json.load(f)
            bj["baselines"] = shared
            with open(BASE / out / "baselines.json", "w", encoding="utf-8") as f:
                json.dump(bj, f, indent=2, allow_nan=False)
    print(f"\n===== Done {ok}/{len(CKPTS)}, failed {fail} =====")


if __name__ == "__main__":
    main()
