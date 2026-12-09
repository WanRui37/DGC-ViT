"""DGC-ViT: dual-granularity structural compression operators.

Structure-agnostic, post-processing operators that act on top of an existing
pruned Vision Transformer:

* :func:`reconstruct_all` — connection reconstruction + neuron compensation.
* :func:`reallocate_all` / :func:`reallocate_all_damage` — budget-preserving
  structural reallocation for input-block reuse.
* :func:`compensate_removed_units` — training-free, teacher-free mean folding.
* :func:`evaluate`, :func:`fold_to_ckpt` — evaluation and export helpers.
"""

from .innovations import (
    attention_supports,
    capture_input,
    compensate_removed_units,
    evaluate,
    fold_to_ckpt,
    load_folded_sd,
    load_teacher_sd,
    reallocate_all,
    reallocate_all_damage,
    reallocate_attention_damage,
    reallocate_attention_reuse,
    reconstruct_all,
    reuse_metric,
)

__all__ = [
    "attention_supports",
    "capture_input",
    "compensate_removed_units",
    "evaluate",
    "fold_to_ckpt",
    "load_folded_sd",
    "load_teacher_sd",
    "reallocate_all",
    "reallocate_all_damage",
    "reallocate_attention_damage",
    "reallocate_attention_reuse",
    "reconstruct_all",
    "reuse_metric",
]

__version__ = "0.1.0"
