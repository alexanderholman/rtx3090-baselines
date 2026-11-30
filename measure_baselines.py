#!/usr/bin/env python3
"""Measure RTX 3090 baselines for EuroHPC Development Access AT2 / AT4.

Run on the home RTX 3090 (24 GB) machine, NOT on the CPU-only VM.
See README.md in this folder. Outputs baselines-3090.json.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MACE_TEST = HERE.parent

def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=False, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mace-venv", default=str(MACE_TEST / ".venv"),
                    help="venv with mace-torch 0.3.17 + CUDA torch")
    ap.add_argument("--out", default=str(HERE / "baselines-3090.json"))
    ap.add_argument("--relax-steps", type=int, default=20)
    args = ap.parse_args()
    py = str(Path(args.mace_venv) / "bin" / "python")
    mace_run = str(Path(args.mace_venv) / "bin" / "mace_run_train")
    out = {"gpu": {}, "at2_train_step": {}, "at4_big_cell": {}}

    smi = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
               "--format=csv"], capture_output=True, text=True)
    out["gpu"]["nvidia_smi"] = smi.stdout.strip()
    print(smi.stdout)

    # --- AT2: training-step time on 264-atom cells, batch 2, float64 ---
    # Build a 20-frame subset of 264-atom train frames, then 1 epoch.
    prep = run([py, str(HERE / "prep_subset.py")], capture_output=True, text=True)
    print(prep.stdout, prep.stderr[-500:] if prep.returncode else "")
    t0 = time.time()
    r = run([mace_run, "--config", str(MACE_TEST / "finetune" / "finetune.yaml"),
             "--train_file", "/tmp/train264_20.xyz",
             "--valid_file", str(MACE_TEST / "dataset_clean" / "val.xyz"),
             "--max_num_epochs", "1", "--name", "baseline_3090_at2",
             "--work_dir", "/tmp/baseline_3090_at2"],
            capture_output=True, text=True)
    wall = time.time() - t0
    # 20 frames / batch 2 = 10 steps per epoch (plus validation overhead)
    out["at2_train_step"] = {"wall_s_1_epoch_20_frames": round(wall, 1),
        "approx_s_per_step": round(wall / 10, 2),
        "note": "20 x 264-atom frames, batch 2, float64, MACE-MP-0 small, "
                "lr 0.001 (finetune.yaml). Includes data load + 1 val pass; "
                "treat as an upper bound on pure step time.",
        "returncode": r.returncode,
        "log_tail": (r.stdout + r.stderr)[-1500:]}
    print("AT2 wall:", wall, "s; returncode:", r.returncode)

    # --- AT4: >1000-atom cell by 2x2x1 tiling of a 264-atom frame ---
    bench = HERE / "bench_big_cell.py"
    bench.write_text('''
import json, time, torch
from ase.io import read
from ase.optimize import BFGS
from mace.calculators import mace_mp
frames = [a for a in read("/home/hatch/workspace/mace-test/dataset_clean/train.xyz", index=":") if len(a) == 264]
base = frames[0]
big = base * (2, 2, 1)
assert len(big) == 1056, len(big)
calc = mace_mp(model="small", device="cuda", default_dtype="float64")
big.calc = calc
t0 = time.time(); e = big.get_potential_energy(); f = big.get_forces()
t_sp = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
res = {"natoms": len(big), "single_point_s": round(t_sp, 2),
       "energy_eV": float(e), "peak_gpu_GB": peak, "relax": {}}
try:
    t0 = time.time()
    opt = BFGS(big, logfile=None)
    opt.run(fmax=0.1, steps=20)
    res["relax"] = {"wall_s_20_steps_max": round(time.time() - t0, 1),
                    "steps": opt.nsteps, "converged": False}
except Exception as ex:
    res["relax"] = {"wall_s": round(time.time() - t0, 1),
                    "error": f"{type(ex).__name__}: {ex}"}
print(json.dumps(res, indent=2))
''')
    r = run([py, str(bench)], capture_output=True, text=True, timeout=3600)
    print(r.stdout[-2000:], r.stderr[-1000:])
    try:
        out["at4_big_cell"] = json.loads(r.stdout[r.stdout.rindex("{"):])
    except Exception:
        out["at4_big_cell"] = {"error": "benchmark did not return JSON",
                               "stdout_tail": r.stdout[-1000:],
                               "stderr_tail": r.stderr[-1000:]}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("Wrote", args.out)

if __name__ == "__main__":
    main()
