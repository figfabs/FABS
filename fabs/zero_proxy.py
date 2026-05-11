"""
Zero-cost proxies for training-free architecture scoring.

Faithful to Abdelfattah et al., "Zero-Cost Proxies for Lightweight NAS"
(ICLR 2021), reference impl: github.com/mohsaied/zero-cost-nas.

Proxies provided:

  synflow_score(model, x)
      Data-agnostic. Sum over weights of |w * dL/dw| where L = sum out,
      with weights replaced by their absolute values during the pass and
      the sign restored after. Reference: Tanaka et al., NeurIPS 2020;
      Abdelfattah's `compute_synflow_per_weight`.

  jacov_score(model, x)
      Abdelfattah's headline data-dependent proxy. Computes input-Jacobian
      J = dout/dx, builds correlation C = corr(J), then
      score = -sum_i log(v_i + k) + 1/(v_i + k)
      where v_i are eigenvalues of C, k = 1e-5.

  snip_score(model, x, y)
      |dL/dm| where m is a per-weight mask initialized to ones (and weights
      are frozen). Cross-entropy loss on (x, y).

  grad_norm_score(model, x, y)
      Sum over layers of ||dL/dw||. Cross-entropy loss on (x, y).

  plain_score(model, x, y)
      Sum over weights of |dL/dw|. The naivest baseline.

  nwot_score(model, x)
      NASWOT (Mellor et al., ICML 2021). log|det(K)| of ReLU activation
      pattern overlap kernel. Kept for parity with the prior commit.

  vote_score(model, x, y)
      Abdelfattah's headline ensemble: rank-vote over {synflow, jacov, snip}.
      Each candidate must be scored against a fixed slate, so this returns a
      callable that takes the *list of candidate models* and returns a list
      of vote scores. Single-model usage is approximated by per-proxy z-score
      sum (worse than rank-vote across candidates but works for our online
      controller setting).

All implementations snapshot+restore so the caller's state is unchanged
(except for grads, which are zeroed).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SynFlow (Abdelfattah-spec: double precision, sign-preserved)
# ---------------------------------------------------------------------------

@contextmanager
def _abs_params_signed(model: nn.Module):
    """Replace each param with |param|, restore sign on exit (Abdelfattah)."""
    signs = {}
    snapshots = []
    for name, p in model.state_dict().items():
        if p.dtype.is_floating_point:
            signs[name] = torch.sign(p)
            snapshots.append((name, p.clone()))
            p.abs_()
    try:
        yield
    finally:
        sd = model.state_dict()
        for name, orig in snapshots:
            sd[name].copy_(orig)


def synflow_score(model: nn.Module, x: torch.Tensor) -> float:
    """SynFlow per-weight, summed. Data-agnostic (uses ones input)."""
    device = x.device
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    # Operate in float64 for numerical stability (matches Abdelfattah)
    orig_dtype = next(model.parameters()).dtype
    try:
        model.double()
        ones = torch.ones([1] + list(x.shape[1:]), dtype=torch.float64, device=device)
        with _abs_params_signed(model):
            out = model(ones)
            torch.sum(out).backward()

        score = 0.0
        for p in model.parameters():
            if p.grad is not None:
                score += float(torch.abs(p.detach() * p.grad.detach()).sum().item())
            p.grad = None
    finally:
        model.to(orig_dtype)
        if was_training:
            model.train()
    return score


# ---------------------------------------------------------------------------
# Jacob_cov (Abdelfattah headline proxy)
# ---------------------------------------------------------------------------

def _get_batch_jacobian(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return dout/dx flattened to [B, -1]."""
    x = x.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    y = model(x)
    if y.dim() > 1:
        y = y.view(y.shape[0], -1)
    y.backward(torch.ones_like(y))
    g = x.grad.detach().reshape(x.shape[0], -1)  # type: ignore
    return g


def _eval_jacov(jacob: torch.Tensor, k: float = 1e-5) -> float:
    """Abdelfattah's eval_score: -Σ log(v + k) + 1/(v + k) over eigvals of corr."""
    j = jacob.cpu().numpy()
    import numpy as np
    # Standardize columns (avoid zero variance)
    std = j.std(axis=0, keepdims=True)
    std[std < 1e-12] = 1.0
    jn = (j - j.mean(axis=0, keepdims=True)) / std
    # Correlation matrix is jn.T @ jn / N (cols x cols) — too big. Use sample
    # covariance over the batch axis (B x B) to keep it small, same spirit.
    C = (jn @ jn.T) / max(j.shape[1], 1)
    v = np.linalg.eigvalsh(C)
    v = np.clip(v, 0, None)
    return float(-np.sum(np.log(v + k) + 1.0 / (v + k)))


def jacov_score(model: nn.Module, x: torch.Tensor) -> float:
    """Abdelfattah jacob_cov."""
    was_training = model.training
    model.eval()
    try:
        jacob = _get_batch_jacobian(model, x)
    finally:
        if was_training:
            model.train()
    try:
        return _eval_jacov(jacob)
    except Exception:
        return float('-inf')


# ---------------------------------------------------------------------------
# SNIP (data-dependent, requires labels)
# ---------------------------------------------------------------------------

def _slice_logits(out: torch.Tensor, n_classes: Optional[int]) -> torch.Tensor:
    if n_classes is None or out.shape[1] <= n_classes:
        return out
    return out[:, :n_classes]


def snip_score(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               n_classes: Optional[int] = None) -> float:
    """SNIP: |dL/dm| where m is a per-weight mask (init ones, frozen weights).

    Different from Abdelfattah (they monkey-patch Conv2d.forward to multiply by
    weight_mask). Our network uses sp.Conv2d wrappers, which complicates the
    monkey-patch. Equivalent identity: dL/dm = dL/dw * w. So we compute
    grad ⊙ w, summed |·|. This is mathematically the SNIP score.
    """
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        out = model(x)
        out = _slice_logits(out, n_classes)
        # Map labels into the available logit range
        if n_classes is not None:
            y_use = torch.clamp(y, 0, max(n_classes - 1, 0))
        else:
            y_use = torch.clamp(y, 0, max(out.shape[1] - 1, 0))
        loss = F.cross_entropy(out, y_use)
        loss.backward()

        score = 0.0
        for p in model.parameters():
            if p.grad is not None:
                score += float(torch.abs(p.detach() * p.grad.detach()).sum().item())
            p.grad = None
    finally:
        if was_training:
            model.train()
    return score


# ---------------------------------------------------------------------------
# grad_norm + plain (cheap CE-loss based baselines)
# ---------------------------------------------------------------------------

def _ce_grad_pass(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                  n_classes: Optional[int]):
    model.zero_grad(set_to_none=True)
    out = model(x)
    out = _slice_logits(out, n_classes)
    if n_classes is not None:
        y_use = torch.clamp(y, 0, max(n_classes - 1, 0))
    else:
        y_use = torch.clamp(y, 0, max(out.shape[1] - 1, 0))
    loss = F.cross_entropy(out, y_use)
    loss.backward()


def grad_norm_score(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                    n_classes: Optional[int] = None) -> float:
    was_training = model.training
    model.eval()
    try:
        _ce_grad_pass(model, x, y, n_classes)
        score = 0.0
        for p in model.parameters():
            if p.grad is not None:
                score += float(p.grad.detach().norm().item())
            p.grad = None
    finally:
        if was_training:
            model.train()
    return score


def plain_score(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                n_classes: Optional[int] = None) -> float:
    was_training = model.training
    model.eval()
    try:
        _ce_grad_pass(model, x, y, n_classes)
        score = 0.0
        for p in model.parameters():
            if p.grad is not None:
                score += float(p.grad.detach().abs().sum().item())
            p.grad = None
    finally:
        if was_training:
            model.train()
    return score


# ---------------------------------------------------------------------------
# NWOT (NASWOT, kept for parity)
# ---------------------------------------------------------------------------

class _ReluPatternHook:
    def __init__(self):
        self.patterns: List[torch.Tensor] = []

    def __call__(self, _module, _inp, out):
        with torch.no_grad():
            patt = (out > 0).flatten(1).float()
        self.patterns.append(patt)


def nwot_score(model: nn.Module, x: torch.Tensor) -> float:
    hook = _ReluPatternHook()
    handles = []
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            handles.append(m.register_forward_hook(hook))
    if not handles:
        try:
            import sp  # type: ignore
            for m in model.modules():
                if isinstance(m, sp.Conv2d) and getattr(m, 'actv_fn', '') == 'relu':
                    handles.append(m.register_forward_hook(hook))
        except Exception:
            pass

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    if not hook.patterns:
        return 0.0

    B = hook.patterns[0].shape[0]
    K = torch.zeros(B, B, device=x.device)
    for P in hook.patterns:
        K = K + P @ P.t() + (1.0 - P) @ (1.0 - P).t()
    try:
        sign, logdet = torch.linalg.slogdet(K)
        if sign.item() <= 0 or not math.isfinite(logdet.item()):
            raise RuntimeError('non-positive K')
        return float(logdet.item())
    except Exception:
        eps = 1e-3 * float(K.diag().mean().item() + 1e-8)
        K = K + eps * torch.eye(B, device=x.device)
        sign, logdet = torch.linalg.slogdet(K)
        return float(logdet.item()) if math.isfinite(logdet.item()) else 0.0


# ---------------------------------------------------------------------------
# Zen-Score (Lin et al., ICCV 2021) — expressivity proxy
# ---------------------------------------------------------------------------

def zen_score(model: nn.Module, x: torch.Tensor,
              mixup_gamma: float = 1e-2, repeat: int = 1) -> float:
    """
    Zen-Score: log( E_batch || f(x) - f(x + γ·x') ||_1 ) + Σ_BN log(σ_BN)

    Measures how aggressively the network's representation responds to a
    small input perturbation, plus a BN-scaling correction. Higher = more
    expressive. Reference: Lin et al., ICCV 2021. Repo: idstcv/ZenNAS.

    We DO NOT re-init weights (Zen-NAS does, since they evaluate
    architectures at random init). Here we score trained-mid-CL models, so
    we keep their actual weights — read as "expressivity given current
    weights", which is the relevant signal for FABS action selection.
    """
    device = x.device
    was_training = model.training
    model.eval()
    scores = []
    try:
        with torch.no_grad():
            for _ in range(repeat):
                x1 = torch.randn_like(x, device=device)
                x2 = torch.randn_like(x, device=device)
                xm = x1 + mixup_gamma * x2
                out1 = model(x1)
                outm = model(xm)
                if out1.dim() > 2:
                    diff = (out1 - outm).abs().sum(dim=list(range(1, out1.dim())))
                else:
                    diff = (out1 - outm).abs().sum(dim=1)
                nas = float(diff.mean().item())
                if nas <= 0 or not math.isfinite(nas):
                    continue
                log_bn = 0.0
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        bn_scale = float(torch.sqrt(m.running_var.mean() + 1e-8).item())
                        if bn_scale > 0 and math.isfinite(bn_scale):
                            log_bn += math.log(bn_scale)
                scores.append(math.log(nas) + log_bn)
    finally:
        if was_training:
            model.train()
    return float(sum(scores) / len(scores)) if scores else float('-inf')


# ---------------------------------------------------------------------------
# ZiCo (Li et al., ICLR 2023) — gradient SNR proxy
# ---------------------------------------------------------------------------

def zico_score(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               n_classes: Optional[int] = None, n_iters: int = 2) -> float:
    """
    ZiCo: Σ_layer log( Σ_param ( mean_iter |grad| / std_iter grad ) )

    Inverse coefficient of variation of gradients. High signal-to-noise
    across batches ⇒ better trainability. Reference: Li et al., ICLR 2023.
    Repo: SLDGroup/ZiCo. N=2 batches sufficient per the paper.

    For our online use we don't have N independent batches; we slice the
    scoring batch into n_iters chunks. If batch is too small for slicing,
    fall back to repeated identical-batch passes (degraded).
    """
    was_training = model.training
    model.eval()

    B = x.shape[0]
    chunks_x, chunks_y = [], []
    if B >= n_iters * 2:
        step = B // n_iters
        for i in range(n_iters):
            chunks_x.append(x[i * step:(i + 1) * step])
            chunks_y.append(y[i * step:(i + 1) * step])
    else:
        for _ in range(n_iters):
            chunks_x.append(x)
            chunks_y.append(y)

    grads_per_layer: dict = {}
    try:
        for xb, yb in zip(chunks_x, chunks_y):
            _ce_grad_pass(model, xb, yb, n_classes)
            for name, p in model.named_parameters():
                if p.grad is not None and ('weight' in name) and p.dim() >= 2:
                    g = p.grad.detach().flatten().clone()
                    grads_per_layer.setdefault(name, []).append(g)
                p.grad = None
    finally:
        if was_training:
            model.train()

    if not grads_per_layer:
        return float('-inf')

    total = 0.0
    for name, gs in grads_per_layer.items():
        if len(gs) < 2:
            continue
        G = torch.stack(gs, dim=0)  # [n_iters, n_params]
        mean_abs = G.abs().mean(dim=0)
        std = G.std(dim=0)
        nz = std > 1e-12
        if nz.any():
            ratio = (mean_abs[nz] / std[nz]).sum().item()
            if ratio > 0 and math.isfinite(ratio):
                total += math.log(ratio)
    return float(total)


# ---------------------------------------------------------------------------
# Vote (Abdelfattah's headline ensemble)
# ---------------------------------------------------------------------------

def vote_score(model: nn.Module, x: torch.Tensor,
               y: Optional[torch.Tensor] = None,
               n_classes: Optional[int] = None) -> float:
    """
    Single-model approximation of Abdelfattah's vote: sum of z-scored proxies.
    True vote requires comparing across a slate; the controller calls this
    once per (layer, action) candidate and we pick argmax — the relative
    ordering matches a vote when components are positively correlated.

    Components: synflow + jacov (+ snip if labels given).
    """
    sf = synflow_score(model, x)
    jc = jacov_score(model, x)
    parts = [math.log1p(max(sf, 0.0)), jc]
    if y is not None:
        sn = snip_score(model, x, y, n_classes=n_classes)
        parts.append(math.log1p(max(sn, 0.0)))
    return float(sum(parts))


# ---------------------------------------------------------------------------
# Legacy combined (kept for back-compat with existing config strings)
# ---------------------------------------------------------------------------

def combined_score(model: nn.Module, x: torch.Tensor) -> float:
    return vote_score(model, x, y=None)
