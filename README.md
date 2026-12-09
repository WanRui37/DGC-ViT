# DGC-ViT

**Dual-Granularity Compression for Vision Transformers**

DGC-ViT provides structure-agnostic, post-processing operators for pruned
Vision Transformers: a support-constrained reconstruction + neuron-compensation
step, and a budget-preserving structural reallocation that aligns attention
masks into shared-support execution groups. Both act on top of any existing
pruning result (LPViT, BLAST, IHP, ...) without changing the pruning budget.

## Highlights

- **Connection reconstruction & neuron compensation** — refit the retained
  attention connections and fold the removed-neuron contribution into the MLP
  bias, leaving the mask and parameter count unchanged.
- **Budget-preserving reallocation for input-block reuse** — replace `d` removed
  tiles with `d` teacher tiles so that minority attention supports become
  shared supports; the tile count and per-column survival are preserved.
- **Training-free** — operators only need a small calibration set and a single
  forward pass; no extra parameters or inference layers are introduced.
- **Pluggable** — works with any `state_dict` whose attention/MLP modules keep
  the standard DeiT naming.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Operators](#operators)
- [Project structure](#project-structure)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Installation

The operators require Python 3.9+, PyTorch 2.0+ and torchvision:

```bash
git clone https://github.com/WanRui37/DGC-ViT.git
cd DGC-ViT
python -m pip install -r requirements.txt
```

The pruning backbone (e.g. LPViT) is expected to be available on `PYTHONPATH`;
`build_model` imports `src.models.models` from the backbone repository.

## Quick start

Apply the operators to a folded (pruned) checkpoint:

```bash
# training-free mean folding only (no teacher required)
python scripts/run_innovations.py --mode mean --ckpt pruned.pth --out runs/mean

# reconstruction + neuron compensation
python scripts/run_innovations.py --mode recon --ckpt pruned.pth --mask rd_curves --out runs/recon

# budget-preserving reallocation for input-block reuse
python scripts/run_innovations.py --mode reuse --ckpt pruned.pth --mask rd_curves --out runs/reuse

# both
python scripts/run_innovations.py --mode both --ckpt pruned.pth --mask rd_curves --out runs/both
```

Each run writes `pruned_innov.pth` and a `report.json` containing the zero-shot
accuracy before/after each operator and the per-layer reconstruction MSE.

As a library:

```python
import torch
from dgcvit import (
    build_model, load_folded_sd, load_teacher_sd,
    reallocate_all, reconstruct_all, compensate_removed_units,
)

student = build_model("deit_small_patch16_224", 100, 224, "cuda")
student.load_state_dict(load_folded_sd("pruned.pth"), strict=False)
teacher = build_model("deit_small_patch16_224", 100, 224, "cuda")
teacher.load_state_dict(load_teacher_sd("rd_curves/mask.pt"), strict=False)

reallocate_all(student, teacher, calib_batches, blocksize=(32, 32), tol=1.05)
reconstruct_all(student, teacher, calib_batches, blocksize=(32, 32), lam_a=1e-2, lam_m=1e-2)
```

## Operators

| Function | Innovation | Input | Output | Budget |
| --- | --- | --- | --- | --- |
| `reconstruct_all` | 2 | pruned ckpt + teacher | refitted weights / bias | unchanged |
| `compensate_removed_units` | 2 | pruned ckpt | folded bias | unchanged |
| `reallocate_all` | 3 | pruned ckpt + teacher | reuse-aligned mask + metrics | tile count unchanged |
| `reallocate_all_damage` | 3 | pruned ckpt + teacher | damage-greedy aligned mask | tile count unchanged |

See [docs/innovations.md](docs/innovations.md) for the formulation.

## Project structure

```
DGC-ViT/
├── dgcvit/
│   ├── __init__.py
│   └── innovations.py      # reconstruction, compensation, reuse operators
├── scripts/
│   └── run_innovations.py  # apply operators to a checkpoint and evaluate
├── docs/
│   └── innovations.md      # formulations and design notes
├── requirements.txt
└── README.md
```

## Citation

```bibtex
@article{wan2026dgcvit,
  title   = {DGC-ViT: Dual-Granularity Compression for Vision Transformers},
  author  = {Wan, Rui and Wang, Dong},
  journal = {The Visual Computer},
  year    = {2026}
}
```

## Acknowledgements

The model construction and pruning masks follow the
[LPViT](https://github.com/WanRui37/LPViT) codebase.
