#!/usr/bin/env python3
"""Apply DGC-ViT post-processing operators to a pruned checkpoint and evaluate.

The script loads a pruned checkpoint (and optionally its dense teacher), applies
one of the operators, reports zero-shot accuracy before/after, and writes a new
checkpoint plus a JSON report.

Examples
--------
    python scripts/run_innovations.py --mode recon  --ckpt pruned.pth --out runs/B
    python scripts/run_innovations.py --mode reuse  --ckpt pruned.pth --out runs/C
    python scripts/run_innovations.py --mode both   --ckpt pruned.pth --out runs/D
    python scripts/run_innovations.py --mode mean   --ckpt pruned.pth --out runs/E

Modes
-----
    baseline   no operator
    recon      support-constrained reconstruction + neuron compensation
    reuse      budget-preserving reallocation for input-block reuse
    both       reuse then reconstruction
    damage     damage-greedy reallocation variant then reconstruction
    mean       training-free mean folding (no teacher needed)
    mr         reuse then mean folding
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.getcwd())

from dgcvit import (  # noqa: E402
    build_model,
    compensate_removed_units,
    evaluate,
    fold_to_ckpt,
    load_folded_sd,
    load_teacher_sd,
    reallocate_all,
    reallocate_all_damage,
    reconstruct_all,
)


def parse_args():
    p = argparse.ArgumentParser(description="DGC-ViT post-processing driver")
    p.add_argument("--mode", default="baseline",
                   choices=["baseline", "recon", "reuse", "both", "damage", "mean", "mr"])
    p.add_argument("--model", default="deit_small_patch16_224")
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--ckpt", required=True, help="pruned (folded) checkpoint")
    p.add_argument("--mask", default="", help="rd_curves mask file or directory")
    p.add_argument("--teacher-ckpt", default="", help="dense teacher checkpoint")
    p.add_argument("--data-root", default="./data/cifar-100")
    p.add_argument("--out", required=True)
    p.add_argument("--lam-a", type=float, default=1e-2)
    p.add_argument("--lam-m", type=float, default=1e-2)
    p.add_argument("--tol", type=float, default=1.05)
    p.add_argument("--bias-scale", type=float, default=1.0)
    p.add_argument("--calib-imgs", type=int, default=320)
    p.add_argument("--eval-imgs", type=int, default=10000)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def find_mask_file(mask_root: str) -> str:
    for root, _dirs, files in os.walk(mask_root):
        for f in files:
            if f.endswith("_mask_.pt"):
                return os.path.join(root, f)
    raise FileNotFoundError(f"no *_mask_.pt under {mask_root}")


def cifar100_loader(root: str, img_size: int, n: int, train: bool, batch: int = 32):
    mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    tf = T.Compose([T.Resize(img_size, antialias=True), T.CenterCrop(img_size),
                    T.ToTensor(), T.Normalize(mean, std)])
    ds = torchvision.datasets.CIFAR100(root=root, train=train, download=False, transform=tf)
    idx = list(range(min(n, len(ds))))
    return DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=4)


def main():
    args = parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)

    if args.teacher_ckpt:
        mask_file = args.teacher_ckpt
        teacher_sd = load_folded_sd(args.teacher_ckpt)
    else:
        mask_file = args.mask if args.mask.endswith(".pt") else find_mask_file(args.mask)
        teacher_sd = load_teacher_sd(mask_file)
    print(f"[info] teacher={mask_file}\n[info] ckpt={args.ckpt}", flush=True)

    student = build_model(args.model, args.num_classes, args.img_size, dev)
    student.load_state_dict(load_folded_sd(args.ckpt), strict=False)
    student.eval()

    teacher = build_model(args.model, args.num_classes, args.img_size, dev)
    teacher.load_state_dict(teacher_sd, strict=False)
    teacher.eval()

    calib = cifar100_loader(args.data_root, args.img_size, args.calib_imgs, train=True)
    eval_ds = cifar100_loader(args.data_root, args.img_size, args.eval_imgs, train=False, batch=100)

    acc0 = evaluate(student, eval_ds, dev)
    print(f"[zero-shot] baseline acc = {acc0:.2f}%", flush=True)
    report = {"mode": args.mode, "zero_shot_baseline": acc0, "layers": {}}

    with torch.no_grad():
        if args.mode in ("reuse", "both", "mr"):
            report["reuse"] = reallocate_all(student, teacher, calib, (32, 32), args.tol, dev)
            report["zero_shot_after_reuse"] = evaluate(student, eval_ds, dev)
            print(f"[zero-shot] after reuse = {report['zero_shot_after_reuse']:.2f}%", flush=True)

        if args.mode in ("mean", "mr"):
            report["compensate"] = compensate_removed_units(student, calib, dev)
            report["zero_shot_after_compensate"] = evaluate(student, eval_ds, dev)
            print(f"[zero-shot] after mean compensation = {report['zero_shot_after_compensate']:.2f}%", flush=True)

        if args.mode == "damage":
            report["damage"] = reallocate_all_damage(student, teacher, calib, (32, 32), 2, dev)
            report["zero_shot_after_damage"] = evaluate(student, eval_ds, dev)
            print(f"[zero-shot] after damage realloc = {report['zero_shot_after_damage']:.2f}%", flush=True)

        if args.mode in ("recon", "both", "damage"):
            stats = reconstruct_all(student, teacher, calib, (32, 32),
                                    args.lam_a, args.lam_m, dev, args.bias_scale)
            report["recon_mse"] = {n: m for n, m in stats}
            report["zero_shot_after_recon"] = evaluate(student, eval_ds, dev)
            print(f"[zero-shot] after recon = {report['zero_shot_after_recon']:.2f}%", flush=True)

    report["zero_shot_final"] = evaluate(student, eval_ds, dev)
    report["elapsed_s"] = time.time() - t0
    print(f"[zero-shot] final acc = {report['zero_shot_final']:.2f}%  ({report['elapsed_s']:.0f}s)", flush=True)

    out_ckpt = os.path.join(args.out, "pruned_innov.pth")
    torch.save(fold_to_ckpt(student, {"innov_mode": args.mode}), out_ckpt)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"[done] saved {out_ckpt} and report.json", flush=True)


if __name__ == "__main__":
    main()
