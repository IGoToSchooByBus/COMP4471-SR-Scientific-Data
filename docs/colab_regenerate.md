# Colab Data Regeneration (reset version)

Goal: generate data with **1000 samples, 3 channels (h/u/v), 21 frames saved every 5 steps**.

> ⚠️ **Cell 1 must be run only once** (it has `rm -rf`; rerunning it creates nested clones). Afterward, edit files directly instead of cloning again.

---

## Cell 1: Reset + Install (run only once)

```python
%cd /content
!rm -rf PDEBench
!apt-get update -qq && apt-get install -y -qq gfortran
!git clone https://github.com/pdebench/PDEBench.git
%cd PDEBench
!pip install -q clawpack hydra-core python-dotenv h5py numpy scipy matplotlib
import os
os.environ["PYTHONPATH"] = "/content/PDEBench" + os.pathsep + os.environ.get("PYTHONPATH", "")
print("Reset + install + PYTHONPATH ✅")
```

## Cell 2: Apply All Modifications (including 3 channels, force-replace the whole method)

```python
from pathlib import Path
import re

# ===== sim_radial_dam_break.py =====
p = Path("pdebench/data_gen/src/sim_radial_dam_break.py")
s = p.read_text()

new_method = '''    def save_state_to_disk(self, data_f, seed_str) -> None:
        T = np.asarray(self.save_state["t"])[::5]
        X = np.asarray(self.save_state["x"])
        Y = np.asarray(self.save_state["y"])
        H = np.expand_dims(np.asarray(self.save_state["h"])[::5], -1)
        U = np.expand_dims(np.asarray(self.save_state["u"])[::5], -1)
        V = np.expand_dims(np.asarray(self.save_state["v"])[::5], -1)
        data = np.concatenate([H, U, V], axis=-1)   # [T/5, H, W, 3]

        data_f.create_dataset(f"{seed_str}/data", data=data, dtype="f")
        data_f.create_dataset(f"{seed_str}/grid/x", data=X, dtype="f")
        data_f.create_dataset(f"{seed_str}/grid/y", data=Y, dtype="f")
        data_f.create_dataset(f"{seed_str}/grid/t", data=T, dtype="f")'''

s = re.sub(r'    def save_state_to_disk\(self, data_f, seed_str\) -> None:.*?(?=\n    def )',
           new_method, s, flags=re.DOTALL)
assert "np.concatenate([H, U, V]" in s, "save_state_to_disk replacement failed"
s = s.replace("        h_in = 2.0", "        h_in = self.inner_height")
p.write_text(s)

# ===== gen_radial_dam_break.py =====
p = Path("pdebench/data_gen/gen_radial_dam_break.py")
s = p.read_text()
s = s.replace("    # config.sim.inner_height = np.random.uniform(1.5, 2.5)",
              "    config.sim.inner_height = rng.uniform(1.5, 2.5)")
s = s.replace("        dam_radius=config.sim.dam_radius,\n        xdim=config.sim.xdim,",
              "        dam_radius=config.sim.dam_radius,\n        inner_height=config.sim.inner_height,\n        xdim=config.sim.xdim,")
s = s.replace('config.output_path = output_path / config.output_path.with_suffix(".h5")',
              'config.output_path = str(output_path.with_suffix(".h5"))')
s = s.replace("scenario.run(T=config.sim.T_end, tsteps=config.sim.n_time_steps, plot=False)",
              "scenario.run(T=config.sim.T_end, tsteps=config.sim.n_time_steps)")
s = re.sub(r"num_samples_final = \d+", "num_samples_final = 1000", s)
p.write_text(s)

# Verification (all 4 must pass)
sim = Path("pdebench/data_gen/src/sim_radial_dam_break.py").read_text()
gen = Path("pdebench/data_gen/gen_radial_dam_break.py").read_text()
print("3 channels:", "np.concatenate([H, U, V]" in sim)
print("inner_height uses parameter:", "h_in = self.inner_height" in sim)
print("output_path fixed:", 'str(output_path.with_suffix(".h5"))' in gen)
print("plot=False removed:", "plot=False" not in gen)
print("num_samples:", re.search(r"num_samples_final = (\d+)", gen).group(1))
```

Run the next step **only after all print `True` (num_samples prints 1000)**.

## Cell 3: Generation (~2 hours)

```python
!find /content/PDEBench -name "*.h5" -delete
!python pdebench/data_gen/gen_radial_dam_break.py
```

## Cell 3.5: Verify channels = 3 (critical!)

```python
import h5py, glob
for f in glob.glob('/content/PDEBench/**/*.h5', recursive=True):
    with h5py.File(f, 'r') as h:
        ks = sorted(h.keys())
        shape = h[ks[0]]['data'].shape
        print(f"num samples: {len(ks)}, data shape: {shape}, channels: {shape[-1]}")
        print("✅ channels = 3" if shape[-1] == 3 else f"❌ channels = {shape[-1]} (should be 3, go back and check Cell 2)")
```

**Only save to Drive after confirming ✅.**

## Cell 4: Save to Google Drive

```python
from google.colab import drive
import shutil, glob
drive.mount('/content/drive')
for f in glob.glob('/content/PDEBench/**/*.h5', recursive=True):
    shutil.copy(f, '/content/drive/MyDrive/')
    print("saved:", f)
```

---

## Verify Back on Windows

```bash
python -c "import h5py; f=h5py.File('data/<filename>.h5','r'); ks=sorted(f.keys()); g=f[ks[0]]; print('num samples:', len(ks)); print('data shape:', g['data'].shape)"
```

Expected: `num samples: 1000`, `data shape: (21, 128, 128, 3)`.
