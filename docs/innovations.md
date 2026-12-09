# DGC-ViT operators: formulations

DGC-ViT acts on top of an existing pruned structure. Let `A` be the retained
mask (attention tiles and coupled MLP neurons), `B(A)` the nominal removal
budget, and `B*` the achieved reference budget. The operators below leave
`B(A)` unchanged.

## 1. Connection reconstruction and neuron compensation

### Attention / fc1 — support-constrained ridge fit

For an output block row `o` with retained support `S_o`, let `X_{S_o}` be the
calibration inputs on that support, `y_o` the dense teacher output on the same
tokens, and `w_o^0` the teacher weights on `S_o`. We solve

```
w_o^ = argmin_w  1/n ||X_{S_o} w - y_o||^2 + lam_a ||w - w_o^0||^2
```

with a closed-form normal equation (`_ridge_solve`). Removed coordinates stay
zero; the positive ridge term anchors the fit to the pretrained representation.

### fc2 — residual compensation

Let `K` be the retained fc2 columns, `z_K` the post-GELU hidden activations,
and

```
V = y_teacher - z_K W_{2,K}^0^T - b_2^0
```

the uncompensated output residual. After token centering we fit

```
B = argmin_B  1/n ||Z^bar B - V^bar||_F^2 + lam_m ||B||_F^2
```

and fold the correction into the existing weights and bias:

```
W_{2,K}^  = W_{2,K}^0 + B^T
b_2^       = b_2^0 + mu_V - B^T mu_Z
```

The offline matrix `B` adds no inference layer. Setting `B = 0` recovers
mean-only compensation.

### Training-free mean folding

`compensate_removed_units` folds the mean contribution of removed units into
the bias without a teacher: for each removed MLP neuron `j`, the mean
post-GELU activation `mu_j` is propagated through the fc2 column
`W_2[:, j]`, and for each removed attention input block the mean input is
propagated through the retained row weights.

## 2. Budget-preserving reallocation for input-block reuse

For output block row `i`, let `S_i` be its retained input-block support.
Rows with identical `S_i` form one execution group that loads a single copy of
the shared activation slice. The reuse ratio is

```
r = 1 - sum_G |S_G| / sum_i |S_i|
```

where `G` ranges over the distinct supports.

A **budget-preserving exchange** drops one retained tile and adds one teacher
tile in the same block row, so the tile count and per-column survival are
unchanged. The exchange search aligns minority supports to the most frequent
support of the same cardinality and accepts a candidate only when the measured
layer output MSE stays within `tol` times the current value:

```
drop = S_i \ T,   add = T \ S_i,   |drop| = |add|
accept iff MSE(W') <= tol * MSE(W)
```

`reallocate_attention_damage` is a damage-greedy variant that scores each
exchange with an analytic delta using `G = X^T X / n` and `R = X^T Y0 / n`,
so a two-block change is evaluated from 32x32 blocks only.
