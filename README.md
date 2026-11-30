# RTX 3090 baselines

Measures the RTX 3090 numbers the EuroHPC Development Access draft needs
(see the sibling repo `grant-compute-triage`): fine-tune seconds/step and
a >1,000-atom relaxation test. Run on the home RTX 3090 (24 GB), not on a
CPU-only VM. Needs `dataset_clean/` (from `mace-delta-models`) and the
`finetune/` files (from `mace-finetune`) alongside this folder.

---

# RTX 3090 baselines for the EuroHPC Development Access draft

Prepared 2026-11-30. The draft at
`~/workspace/mace-test/grant-triage/drafts-lambda-eurohpc-dev-2026-11-29.md`
has `[INSERT MEASURED RTX 3090 BASELINE]` placeholders in acceptance
tests AT2 and AT4. This fills them — run it on the home RTX 3090
(24 GB), not on this CPU-only VM.

## What it measures

- **AT2 — fine-tune step time:** seconds per training step for naive
  fine-tuning of MACE-MP-0 small, batch 2, float64, on 264-atom cells
  (the largest cleaned frames; 139 of the 470 train frames are 264 atoms).
  Uses the real `finetune/finetune.yaml` (lr 0.001, energy/forces
  weights 10), restricted to a 20-frame 264-atom subset for 1 epoch so
  the timing run takes minutes, not the full 1–3 h.
- **AT4 — >1,000-atom relaxation:** builds a 1,056-atom cell by 2x2x1
  tiling of a 264-atom cleaned frame (no DFT reference exists for it —
  it is a scaling benchmark only, not training data), then times a
  MACE-MP-0 small single-point + a capped BFGS relaxation attempt
  (max 20 steps). Records wall time, peak GPU memory, and whether it
  OOMs / times out — the draft accepts "not feasible — OOM/timeout"
  as a measured answer.
- Also records `nvidia-smi` output, torch/CUDA versions, and
  MACE-MP-0 small inference time on one 264-atom frame.

## Run (on the RTX 3090 machine)

```bash
# Copy this folder + dataset_clean/ + finetune/ to the 3090 machine,
# keeping the same relative layout (or edit the paths at the top of
# measure_baselines.py). Use a venv/conda env with mace-torch 0.3.17
# and torch with CUDA, same as the fine-tune setup.
cd rtx3090-baselines
python measure_baselines.py --mace-venv /path/to/mace-venv --out baselines-3090.json
```

Takes ~10–20 min. Results go to `baselines-3090.json`; paste the two
numbers into the EuroHPC draft:
- AT2: `s_per_step` (264-atom cell, batch 2, float64)
- AT4: `relax_1056_wall_s` (or "not feasible — OOM/timeout" with the
  recorded peak memory)

Do NOT submit the EuroHPC draft with the placeholders still in place
(red-team audit, point 5).
