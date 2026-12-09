# DGC-ViT

**Dual-Granularity Compression for Vision Transformers**

DGC-ViT provides structure-agnostic, post-processing operators for pruned
Vision Transformers: a support-constrained reconstruction + neuron-compensation
step, and a budget-preserving structural reallocation that aligns attention
masks into shared-support execution groups. Both act on top of any existing
pruning result (LPViT, BLAST, IHP, ...) without changing the pruning budget.

![Compression behavior and module-wise structural sensitivity](./pic/fig1.png)

## Highlights

- **Marginal-damage-balanced budget allocation** — compare attention tiles and
  coupled MLP neurons through cost-normalized block-output perturbations, and
  establish a reference allocation of the shared sparsity budget.
- **Connection reconstruction & neuron compensation** — refit the retained
  attention connections and fold the removed-neuron contribution into the MLP
  bias, leaving the mask and parameter count unchanged.
- **Budget-preserving reallocation for input-block reuse** — exchange removed
  and retained units at matched parameter cost, aligning minority attention
  supports into shared-support execution groups.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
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

See [docs/innovations.md](docs/innovations.md) for the formulation and design notes.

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
├── pic/
│   └── fig1.png            # compression behavior and module-wise sensitivity
├── requirements.txt
└── README.md
```

## Acknowledgements

The model construction and pruning masks follow the
[LPViT](https://github.com/WanRui37/LPViT) codebase.
