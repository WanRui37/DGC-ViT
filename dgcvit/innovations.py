"""DGC-ViT post-processing operators: reconstruction, compensation and reuse.

This module implements two structure-agnostic behaviours that act *on top of*
an existing pruned structure (the pruning itself is provided by the caller):

Innovation 2 — connection reconstruction and neuron compensation
    * Attention / fc1: support-constrained ridge regression on the retained
      input support of each output block row, fitted to the dense teacher
      output on the same calibration inputs. Removed tiles stay zero.
    * fc2: a residual ridge fit of the removed-neuron contribution, folded
      into the fc2 weights and bias in place (no extra inference layer).

Innovation 3 — budget-preserving structural reallocation for input-block reuse
    * Group attention output block rows by their retained input-block support.
      Rows sharing the same support form one execution group that loads a
      single activation slice.
    * Budget-preserving exchanges (drop one tile, add one tile; tile count and
      per-column survival unchanged) align minority supports to the most
      frequent support of the same cardinality, which increases the number of
      shared-support groups.
    * Candidates are accepted only when the measured layer output MSE stays
      within ``tol`` times the current value, and the added tile takes its
      weights from the dense teacher.

All functions operate on ``state_dict`` / already-built models and do not
depend on DALI.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Checkpoint helpers
# --------------------------------------------------------------------------
def load_teacher_sd(mask_path: str) -> dict:
    """Recover the dense teacher weights from an ``rd_curves`` mask file."""
    raw = torch.load(mask_path, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw)
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_orig"):
            out[k[: -len("_orig")]] = v
        elif k.endswith(".weight_mask"):
            continue
        else:
            out[k] = v
    return out


def load_folded_sd(ckpt_path: str) -> dict:
    """Load an already-folded (exported) checkpoint."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return raw.get("model", raw)


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------
def build_model(name: str, num_classes: int, img_size: int, device):
    import src.models.models as M  # LPViT model factory

    factory = M.__dict__[name]
    model = factory(num_classes=num_classes, img_size=img_size)
    return model.to(device).eval()


@torch.no_grad()
def capture_input(model, module_name: str, batches, device, max_tokens=20000):
    """Run a forward pass and collect the inputs of ``module_name``."""
    store = {}

    def hook(_m, inp):
        store.setdefault("x", []).append(inp[0].detach().reshape(-1, inp[0].shape[-1]))

    mod = dict(model.named_modules())[module_name]
    h = mod.register_forward_pre_hook(hook)
    try:
        for x, _y in batches:
            model(x.to(device, non_blocking=True))
    finally:
        h.remove()
    X = torch.cat(store["x"], dim=0)
    if X.shape[0] > max_tokens:
        idx = torch.randperm(X.shape[0], device=X.device)[:max_tokens]
        X = X[idx]
    return X


# --------------------------------------------------------------------------
# Innovation 2: support-constrained reconstruction
# --------------------------------------------------------------------------
def _ridge_solve(A: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    """Closed-form solution of ``min ||AW - Y||^2 + lam||W||^2`` (A: n x p)."""
    n, p = A.shape
    G = A.t() @ A / n
    G = G + lam * torch.eye(p, device=A.device, dtype=A.dtype)
    R = A.t() @ Y / n
    return torch.linalg.solve(G, R)


@torch.no_grad()
def recon_attention_layer(model, teacher_w, teacher_b, module_name, X, blocksize, lam):
    """Support-constrained ridge reconstruction per output block row; removed tiles stay 0."""
    mod = dict(model.named_modules())[module_name]
    W = mod.weight.detach()
    b = mod.bias.detach() if mod.bias is not None else None
    Wt, bt = teacher_w, teacher_b
    Y0 = X @ Wt.t() + (bt if bt is not None else 0)
    out_dim, in_dim = W.shape
    bo, bi = blocksize
    mask = (W.abs().view(out_dim // bo, bo, in_dim // bi, bi).sum(dim=(1, 3)) > 0)  # (ob, ib)
    Wn = torch.zeros_like(W)
    for i in range(out_dim // bo):
        cols = mask[i].nonzero(as_tuple=False).flatten()
        if cols.numel() == 0:
            continue
        S = torch.cat([torch.arange(c * bi, (c + 1) * bi, device=W.device) for c in cols])
        rows = slice(i * bo, (i + 1) * bo)
        sol = _ridge_solve(X[:, S], Y0[:, rows], lam)  # (|S|, bo)
        Wn[rows, S] = sol.t()
    mod.weight.copy_(Wn)
    return float(((X @ Wn.t() + (b if b is not None else 0) - Y0) ** 2).mean())


@torch.no_grad()
def recon_mlp_fc1(model, teacher_w, teacher_b, module_name, X, blocksize, lam):
    """Reconstruct retained fc1 rows to the teacher pre-activation."""
    mod = dict(model.named_modules())[module_name]
    W = mod.weight.detach()
    Wt, bt = teacher_w, teacher_b
    Y0 = X @ Wt.t() + (bt if bt is not None else 0)
    out_dim, in_dim = W.shape
    bo, bi = blocksize
    mask = (W.abs().view(out_dim // bo, bo, in_dim // bi, bi).sum(dim=(1, 3)) > 0)
    Wn = torch.zeros_like(W)
    for i in range(out_dim // bo):
        cols = mask[i].nonzero(as_tuple=False).flatten()
        if cols.numel() == 0:
            continue
        S = torch.cat([torch.arange(c * bi, (c + 1) * bi, device=W.device) for c in cols])
        rows = slice(i * bo, (i + 1) * bo)
        sol = _ridge_solve(X[:, S], Y0[:, rows], lam)
        Wn[rows, S] = sol.t()
    mod.weight.copy_(Wn)
    return float(((X @ Wn.t() + (bt if bt is not None else 0) - Y0) ** 2).mean())


@torch.no_grad()
def recon_mlp_fc2(model, teacher_fc1, teacher_fc2, module_name, X_block, lam, bias_scale=1.0):
    """Residual compensation for fc2: fit the removed-neuron contribution on retained columns."""
    mods = dict(model.named_modules())
    fc1, fc2 = mods[module_name], mods[module_name.replace("fc1", "fc2")]
    W2 = fc2.weight.detach()
    b2 = fc2.bias.detach().clone()
    W2t = teacher_fc2[0]

    z = F.gelu(X_block @ fc1.weight.detach().t() + fc1.bias.detach())
    y_cur = z @ W2.t() + b2
    y_tea = F.gelu(X_block @ teacher_fc1[0].t() + teacher_fc1[1]) @ W2t.t() + teacher_fc2[1]
    V = y_tea - y_cur

    keep_cols = W2.abs().sum(dim=0).nonzero(as_tuple=False).flatten()
    if keep_cols.numel() == 0:
        return 0.0
    ZK = z[:, keep_cols]
    muZ = ZK.mean(dim=0, keepdim=True)
    muV = V.mean(dim=0, keepdim=True)
    B = _ridge_solve(ZK - muZ, V - muV, lam)  # (|K|, d_out)
    W2[:, keep_cols] += B.t()
    b2 += float(bias_scale) * (muV - muZ @ B).squeeze(0)
    fc2.weight.copy_(W2)
    fc2.bias.copy_(b2)
    y_new = z @ W2.t() + b2
    return float(((y_new - y_tea) ** 2).mean())


@torch.no_grad()
def reconstruct_all(model, teacher, batches, blocksize=(32, 32), lam_a=1e-2, lam_m=1e-2,
                    device="cuda", bias_scale=1.0, log=print):
    """Reconstruct attention and MLP blocks in network order; return per-layer stats."""
    stats = []
    tmods = dict(teacher.named_modules())
    blocks = [n for n, m in model.named_modules() if n.endswith(".attn.qkv")]
    for qkv_name in blocks:
        blk = qkv_name.rsplit(".", 2)[0]
        x1 = capture_input(model, blk + ".norm1", batches, device)
        mse = recon_attention_layer(model, tmods[qkv_name].weight.detach(),
                                    tmods[qkv_name].bias.detach(), qkv_name, x1, blocksize, lam_a)
        stats.append((qkv_name, mse))

        x2 = capture_input(model, blk + ".attn.proj", batches, device)
        pn = blk + ".attn.proj"
        mse = recon_attention_layer(
            model, tmods[pn].weight.detach(),
            tmods[pn].bias.detach() if tmods[pn].bias is not None else None,
            pn, x2, blocksize, lam_a)
        stats.append((pn, mse))

        x3 = capture_input(model, blk + ".norm2", batches, device)
        f1 = blk + ".mlp.fc1"
        mse = recon_mlp_fc1(model, tmods[f1].weight.detach(), tmods[f1].bias.detach(),
                            f1, x3, blocksize, lam_m)
        stats.append((f1, mse))

        tfc1 = (tmods[f1].weight.detach(), tmods[f1].bias.detach())
        tfc2 = (tmods[blk + ".mlp.fc2"].weight.detach(), tmods[blk + ".mlp.fc2"].bias.detach())
        mse = recon_mlp_fc2(model, tfc1, tfc2, f1, x3, lam_m, bias_scale)
        stats.append((blk + ".mlp.fc2", mse))
        log(f"[recon] block done {blk}  fc2 mse={mse:.5f}")
    return stats


# --------------------------------------------------------------------------
# Innovation 3: input-block reuse and budget-preserving reallocation
# --------------------------------------------------------------------------
def attention_supports(W: torch.Tensor, blocksize=(32, 32)):
    """Return the (ob x ib) boolean block mask of a projection weight."""
    out_dim, in_dim = W.shape
    bo, bi = blocksize
    assert out_dim % bo == 0 and in_dim % bi == 0
    return W.abs().view(out_dim // bo, bo, in_dim // bi, bi).sum(dim=(1, 3)) > 0


def reuse_metric(mask: torch.Tensor) -> float:
    """Reuse ratio ``r = 1 - sum_G |S_G| / sum_i |S_i|`` over identical-support row groups."""
    rows = [frozenset(mask[i].nonzero(as_tuple=False).flatten().tolist())
            for i in range(mask.shape[0])]
    total = sum(len(s) for s in rows)
    if total == 0:
        return 0.0
    uniq = set(rows)
    return 1.0 - sum(len(s) for s in uniq) / total


@torch.no_grad()
def reallocate_attention_reuse(model, teacher_w, module_name, X, blocksize=(32, 32),
                               tol=1.05, log=print):
    """Budget-preserving exchange: align minority supports to the most frequent support."""
    mod = dict(model.named_modules())[module_name]
    W = mod.weight.detach()
    mask = attention_supports(W, blocksize)
    r0 = reuse_metric(mask)
    n_rows = mask.shape[0]
    Y0 = X @ teacher_w.t()
    cur_mse = float(((X @ W.t() + (mod.bias if mod.bias is not None else 0) - Y0) ** 2).mean())
    bo, bi = blocksize

    by_size = {}
    for i in range(n_rows):
        s = frozenset(mask[i].nonzero(as_tuple=False).flatten().tolist())
        by_size.setdefault(len(s), []).append(s)
    target = {}
    for k, sets in by_size.items():
        freq = {}
        for s in sets:
            freq[s] = freq.get(s, 0) + 1
        target[k] = max(freq.items(), key=lambda kv: kv[1])[0]

    Wn = W.clone()
    n_swaps = 0
    col_keep = mask.sum(dim=0)
    for i in range(n_rows):
        S = frozenset(mask[i].nonzero(as_tuple=False).flatten().tolist())
        T = target[len(S)]
        if S == T:
            continue
        drop = list(S - T)
        add = list(T - S)
        if len(drop) != len(add):
            continue
        cand = Wn.clone()
        ok = True
        for d, a in zip(drop, add):
            if col_keep[d] <= 1:
                ok = False
                break
            cand[i * bo:(i + 1) * bo, d * bi:(d + 1) * bi] = 0
            cand[i * bo:(i + 1) * bo, a * bi:(a + 1) * bi] = \
                teacher_w[i * bo:(i + 1) * bo, a * bi:(a + 1) * bi]
        if not ok:
            continue
        mse_new = float(((X @ cand.t() + (mod.bias if mod.bias is not None else 0) - Y0) ** 2).mean())
        if mse_new <= cur_mse * tol:
            Wn = cand
            cur_mse = mse_new
            for d in drop:
                col_keep[d] -= 1
            for a in add:
                col_keep[a] += 1
            n_swaps += len(drop)
    mod.weight.copy_(Wn)
    r1 = reuse_metric(attention_supports(Wn, blocksize))
    log(f"[reuse] {module_name}: swaps={n_swaps} r {r0:.3f}->{r1:.3f} mse={cur_mse:.5f}")
    return dict(r0=r0, r1=r1, swaps=n_swaps, mse=cur_mse)


@torch.no_grad()
def reallocate_all(model, teacher, batches, blocksize=(32, 32), tol=1.05, device="cuda", log=print):
    out = {}
    tws = dict(teacher.named_modules())
    for qkv_name in [n for n, m in model.named_modules() if n.endswith(".attn.qkv")]:
        blk = qkv_name.rsplit(".", 2)[0]
        x1 = capture_input(model, blk + ".norm1", batches, device)
        out[qkv_name] = reallocate_attention_reuse(
            model, tws[qkv_name].weight.detach(), qkv_name, x1, blocksize, tol, log)
        x2 = capture_input(model, blk + ".attn.proj", batches, device)
        pn = blk + ".attn.proj"
        out[pn] = reallocate_attention_reuse(
            model, tws[pn].weight.detach(), pn, x2, blocksize, tol, log)
    return out


# --------------------------------------------------------------------------
# Evaluation / export
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    correct = total = 0
    for bi, (x, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)


def fold_to_ckpt(model, extra=None):
    """Export the current model to the same checkpoint format as the base pipeline."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
          if not k.endswith("_mask") and not k.endswith("weight_orig")}
    out = {"model": sd, "strategy": "lpvit"}
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------
# Damage-based reallocation variant
# --------------------------------------------------------------------------
@torch.no_grad()
def reallocate_attention_damage(model, teacher_w, module_name, X, blocksize=(32, 32),
                                steps=2, log=print):
    """Budget-preserving, damage-greedy exchange using an analytic output-MSE delta.

    MSE(W) = tr(W G W^T) - 2 tr(W R^T) + const with G = X^T X / n and
    R = X^T Y0 / n, so a two-block change can be scored from 32x32 blocks only.
    """
    mod = dict(model.named_modules())[module_name]
    W = mod.weight.detach()
    out_dim, in_dim = W.shape
    bo, bi = blocksize
    n = X.shape[0]
    Y0 = X @ teacher_w.t()
    G = (X.t() @ X) / n
    R = (X.t() @ Y0) / n
    ob, ib = out_dim // bo, in_dim // bi

    def term(Wb, cc, I):
        block = G[cc * bi:(cc + 1) * bi, cc * bi:(cc + 1) * bi]
        rr = R[cc * bi:(cc + 1) * bi, I * bo:(I + 1) * bo]
        return (Wb @ block * Wb).sum() - 2.0 * (Wb * rr.t()).sum()

    mask = attention_supports(W, blocksize)
    col_keep = mask.sum(dim=0)
    n_swaps = 0
    for I in range(ob):
        rows = slice(I * bo, (I + 1) * bo)
        WI = W[rows].clone()
        for _ in range(steps):
            keep_cols = [c for c in range(ib) if WI[:, c * bi:(c + 1) * bi].abs().sum() > 0]
            rm_cols = [c for c in range(ib) if c not in keep_cols]
            if not keep_cols or not rm_cols:
                break
            best = None
            for j in keep_cols:
                if col_keep[j] <= 1 and mask[I, j]:
                    continue
                Wj = WI[:, j * bi:(j + 1) * bi]
                for a in rm_cols:
                    Wa = WI[:, a * bi:(a + 1) * bi]
                    Wta = teacher_w[rows, a * bi:(a + 1) * bi]
                    cross = (Wj @ G[j * bi:(j + 1) * bi, a * bi:(a + 1) * bi] * Wa).sum()
                    delta = (term(Wta, a, I) - term(Wj, j, I)
                             - 2.0 * cross + 2.0 * term(Wa, a, I))
                    if best is None or delta < best[0]:
                        best = (delta.item(), j, a)
            if best is None or best[0] >= 0:
                break
            _, j, a = best
            WI[:, j * bi:(j + 1) * bi] = 0
            WI[:, a * bi:(a + 1) * bi] = teacher_w[rows, a * bi:(a + 1) * bi]
            col_keep[j] -= 1
            col_keep[a] += 1
            n_swaps += 1
        W[rows] = WI
    mod.weight.copy_(W)
    pred = X @ W.t()
    mse = float(((pred - Y0) ** 2).mean())
    log(f"[realloc-dmg] {module_name}: swaps={n_swaps} mse={mse:.5f}")
    return dict(swaps=n_swaps, mse=mse)


@torch.no_grad()
def reallocate_all_damage(model, teacher, batches, blocksize=(32, 32), steps=2,
                          device="cuda", log=print):
    out = {}
    tws = dict(teacher.named_modules())
    for qkv_name in [n for n, m in model.named_modules() if n.endswith(".attn.qkv")]:
        blk = qkv_name.rsplit(".", 2)[0]
        x1 = capture_input(model, blk + ".norm1", batches, device)
        out[qkv_name] = reallocate_attention_damage(
            model, tws[qkv_name].weight.detach(), qkv_name, x1, blocksize, steps, log)
        pn = blk + ".attn.proj"
        x2 = capture_input(model, pn, batches, device)
        out[pn] = reallocate_attention_damage(
            model, tws[pn].weight.detach(), pn, x2, blocksize, steps, log)
    return out


# --------------------------------------------------------------------------
# Innovation 2 (structure-agnostic, training-free compensation)
# --------------------------------------------------------------------------
@torch.no_grad()
def compensate_removed_units(model, batches, device, log=print):
    """Fold the mean contribution of removed units into the bias.

    No new parameters and no mask changes are introduced, and no teacher is
    required. MLP: the mean post-GELU activation of each removed neuron is
    propagated through its fc2 column into ``fc2.bias``. Attention: the mean
    input of each removed input block is propagated through the retained row
    weights into the bias (layers with a bias only).
    """
    mods = dict(model.named_modules())
    means = {}
    hooks = []

    def mk(name):
        def h(_m, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            if name in means:
                means[name][0] += x.sum(0)
                means[name][1] += x.shape[0]
            else:
                means[name] = [x.sum(0), x.shape[0]]
        return h

    targets = [n for n, m in mods.items() if n.endswith(('.attn.qkv', '.attn.proj', '.mlp.fc1'))]
    Xstore = {}

    def mk_full(name):
        def h(_m, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            if name not in Xstore:
                Xstore[name] = x[: min(x.shape[0], 8192)].clone()
        return h

    full_hooks = [mods[n].register_forward_pre_hook(mk_full(n))
                  for n in targets if n.endswith('.mlp.fc1')]
    for n in targets:
        hooks.append(mods[n].register_forward_pre_hook(mk(n)))
    try:
        for x, _y in batches:
            model(x.to(device, non_blocking=True))
    finally:
        for h in hooks + full_hooks:
            h.remove()

    n_mlp = n_attn = 0
    for n in targets:
        mu = (means[n][0] / max(means[n][1], 1)).to(device)
        mod = mods[n]
        if mod.bias is None:
            continue
        W = mod.weight.detach()
        if n.endswith('.mlp.fc1'):
            z = F.gelu(Xstore[n] @ W.t() + mod.bias.detach())  # (n_tok, h)
            mu_h = z.mean(dim=0)
            rem = (W.abs().sum(1) == 0).nonzero(as_tuple=False).flatten()
            if rem.numel():
                fc2 = mods[n.replace('fc1', 'fc2')]
                W2 = fc2.weight.detach()
                fc2.bias.add_(W2[:, rem] @ mu_h[rem])
                n_mlp += 1
        else:
            rem_cols = (W.abs().sum(0) == 0).nonzero(as_tuple=False).flatten()
            if rem_cols.numel():
                mod.bias.add_(W[:, rem_cols] @ mu[rem_cols])
                n_attn += 1
    log(f"[compensate] folded means: mlp_layers={n_mlp}, attn_layers={n_attn}")
    return dict(mlp=n_mlp, attn=n_attn)
