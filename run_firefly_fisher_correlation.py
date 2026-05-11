"""R7 — Spearman correlation between Firefly importance scores and Fisher diagonals.

Closes audit gap A2 (paper §5.1.2 claims ρ=0.71 firefly↔fisher with no script).

Replicates the Firefly importance computation from `fabs/network_resnet.py:368-393`
(spffn machinery, 7-alpha pass per paper eq. 4) and computes per-output-channel
Fisher diagonal F_ii = 0.5 * E[(∂L/∂θ_i)²] on the SAME splittable channels.

Granularity choice: per-output-channel Fisher is the mean of F_ii over
(C_in × kh × kw + bias) entries that map to each output channel — matches
the granularity at which Firefly self.w is computed (one scalar per output
channel via spffn_update_w).

Setup:
- Backbone: FABSResNet18 (nf=20, n_classes=2)
- Dataset: Split-CIFAR-10 task 0 only (classes pulled by build_task_splits seed 42)
- Checkpoint: results/fabs_resnet18_seed42_checkpoint.pt holds end-of-task-4 weights
  (grown), NOT end-of-task-0. R7 retrains task 0 from scratch with seed 42 to
  obtain a clean end-of-task-0 model. ~25min add-on.

Outputs:
- results/firefly_fisher_correlation.json — per-layer ρ + overall ρ + bootstrap
  CI + permutation p-value
- stdout one-liner: [R7] firefly↔fisher overall ρ=X.XX (95% CI […], n=X, p=X)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import time
import random
import numpy as np
import torch
from scipy import stats

import config

# --- Override BEFORE FABS import (default-arg capture trap) ---
config.N_ITERS_PER_TASK = 5
config.EPOCHS_PER_ITER = 2
config.N_TASKS = 5
config.N_CLASSES_PER_TASK = 2
config.MAX_TASKS = max(config.MAX_TASKS, 5)
config.DIM_HIDDEN = 32
config.MAX_PARAMS = 3000000
config.REPLAY_SIZE = 500
config.BATCH_SIZE = 128
config.CONTROLLER_TYPE = 'rl'
config.DERPP_ALPHA = 0.5
config.DERPP_BETA = 0.5

from data.cifar10_tasks import build_task_splits
from fabs.network_resnet import FABSResNet18


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--data_root', type=str, default='./data/cifar10')
    p.add_argument('--n_batches', type=int, default=2,
                   help='spffn forward-pass batches per alpha (matches config.N_BATCHES_SPLIT)')
    p.add_argument('--fisher_batches', type=int, default=20,
                   help='batches for Fisher diagonal estimate (~2560 samples at bs=128)')
    p.add_argument('--bootstrap_n', type=int, default=1000)
    p.add_argument('--perm_n', type=int, default=10000)
    p.add_argument('--output', type=str, default='results/firefly_fisher_correlation.json')
    return p.parse_args()


def per_channel_fisher(model, loader, n_batches, device):
    """Compute Fisher diagonal F_ii = E[(∂L/∂θ_i)²] per output channel for each
    splittable conv layer. Returns dict {layer_idx: tensor[C_out]}.
    """
    model.eval()
    sq_grad_acc = {}
    n = 0
    criterion = torch.nn.CrossEntropyLoss()
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        out = model.forward(x)
        K = config.N_CLASSES_PER_TASK
        out_t0 = out[:, :K] if out.shape[1] >= K else out
        loss = criterion(out_t0, y)
        loss.backward()
        for layer_idx in model.layers_to_split:
            layer = model.net[layer_idx]
            w = layer.module.weight
            if w.grad is None:
                continue
            g_sq = (w.grad.detach() ** 2)  # [C_out, C_in, kh, kw]
            if layer_idx not in sq_grad_acc:
                sq_grad_acc[layer_idx] = torch.zeros(g_sq.shape[0], device=device)
            per_out = g_sq.view(g_sq.shape[0], -1).mean(dim=1)
            sq_grad_acc[layer_idx] += per_out
        n += 1
    if n == 0:
        return {}
    fisher = {k: (v / n).cpu().numpy() for k, v in sq_grad_acc.items()}
    return fisher


def per_channel_firefly(model, dataset, n_batches, device):
    """Run spffn() to populate self.w per splittable layer, then snapshot.
    Note: spffn() calls spffn_add_new which expands layers internally —
    we read self.w (importance scores per ORIGINAL output channel) BEFORE
    any spffn_active_grow happens.
    """
    model.eval()
    model.spffn(dataset, n_batches)
    importance = {}
    for layer_idx in model.layers_to_split:
        layer = model.net[layer_idx]
        w = layer.w
        if isinstance(w, torch.Tensor):
            w_np = w.detach().cpu().numpy()
        elif isinstance(w, (int, float)):
            w_np = np.array([])
        else:
            w_np = np.asarray(w)
        cout = layer.module.weight.shape[0] - layer.eout
        importance[layer_idx] = w_np[:cout] if w_np.size >= cout else w_np
    return importance


def bootstrap_rho(x, y, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    rhos = []
    n_pts = len(x)
    for _ in range(n):
        idx = rng.integers(0, n_pts, n_pts)
        if len(set(x[idx])) < 2 or len(set(y[idx])) < 2:
            continue
        r, _ = stats.spearmanr(x[idx], y[idx])
        if not np.isnan(r):
            rhos.append(r)
    if not rhos:
        return float('nan'), float('nan')
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def perm_pvalue(x, y, observed_rho, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    abs_obs = abs(observed_rho)
    hits = 0
    valid = 0
    for _ in range(n):
        y_perm = rng.permutation(y)
        r, _ = stats.spearmanr(x, y_perm)
        if not np.isnan(r):
            valid += 1
            if abs(r) >= abs_obs:
                hits += 1
    return float(hits / max(valid, 1))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"[R7] seed={args.seed}, device={device}")
    print(f"[R7] checkpoint state = end_of_task_4 (existing) → retraining task 0 fresh")

    # Build all 5 tasks (we only use task 0 here, but build_task_splits expects full split)
    tasks = build_task_splits(
        n_tasks=5,
        n_classes_per_task=2,
        data_root=args.data_root,
    )
    task0 = tasks[0]
    train_loader = task0['train_loader']
    val_loader = task0['val_loader']
    train_dataset = task0['train_dataset']

    # Build fresh FABSResNet18 (matches headline config)
    model = FABSResNet18(n_classes=config.N_CLASSES_PER_TASK, device=device, nf=20)
    model.create_optimizer()

    # Train task 0 to convergence (matches iters_per_task=5 × epochs_per_iter=2 = 10 epochs)
    print(f"[R7] training task 0 ({config.N_ITERS_PER_TASK * config.EPOCHS_PER_ITER} epochs)")
    t0 = time.time()
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for ep in range(config.N_ITERS_PER_TASK * config.EPOCHS_PER_ITER):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            model.optimizer.zero_grad()
            loss = criterion(model.forward(x), y)
            loss.backward()
            model.optimizer.step()
    train_time = time.time() - t0
    print(f"[R7] task 0 trained, wall={train_time/60:.1f}min")

    # --- Compute Fisher BEFORE spffn (since spffn expands layers) ---
    print(f"[R7] computing Fisher diagonals on {args.fisher_batches} batches")
    fisher = per_channel_fisher(model, train_loader, args.fisher_batches, device)

    # --- Compute Firefly importance via spffn machinery ---
    print(f"[R7] computing Firefly importance via spffn (n_batches={args.n_batches})")
    importance = per_channel_firefly(model, train_dataset, args.n_batches, device)

    # --- Spearman per layer + overall ---
    per_layer = []
    all_x = []
    all_y = []
    for layer_idx in sorted(set(fisher.keys()) & set(importance.keys())):
        f = fisher[layer_idx]
        i = importance[layer_idx]
        n_match = min(len(f), len(i))
        f, i = f[:n_match], i[:n_match]
        if n_match < 4:
            per_layer.append({
                "layer_idx": int(layer_idx), "n_channels": int(n_match),
                "rho": None, "ci95": [None, None], "p": None,
                "note": "insufficient channels for Spearman"
            })
            continue
        rho, _ = stats.spearmanr(i, f)
        ci_lo, ci_hi = bootstrap_rho(i, f, n=args.bootstrap_n, seed=args.seed)
        p = perm_pvalue(i, f, rho, n=args.perm_n, seed=args.seed)
        per_layer.append({
            "layer_idx": int(layer_idx),
            "n_channels": int(n_match),
            "rho": float(rho),
            "ci95": [float(ci_lo), float(ci_hi)],
            "p": float(p),
        })
        all_x.append(i)
        all_y.append(f)

    if all_x:
        x_all = np.concatenate(all_x)
        y_all = np.concatenate(all_y)
        rho_all, _ = stats.spearmanr(x_all, y_all)
        ci_lo, ci_hi = bootstrap_rho(x_all, y_all, n=args.bootstrap_n, seed=args.seed)
        p_all = perm_pvalue(x_all, y_all, rho_all, n=args.perm_n, seed=args.seed)
        overall = {
            "rho": float(rho_all),
            "ci95": [float(ci_lo), float(ci_hi)],
            "p": float(p_all),
            "n_channels": int(len(x_all)),
        }
    else:
        overall = {"rho": None, "ci95": [None, None], "p": None, "n_channels": 0,
                   "note": "no valid layers"}

    out = {
        "checkpoint_state": "end_of_task_0_retrained",
        "seed": args.seed,
        "backbone": "resnet18",
        "n_layers": len(per_layer),
        "n_batches_spffn": args.n_batches,
        "fisher_batches": args.fisher_batches,
        "bootstrap_n": args.bootstrap_n,
        "perm_n": args.perm_n,
        "per_layer": per_layer,
        "overall": overall,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)

    if overall.get("rho") is not None:
        print(f"[R7] firefly↔fisher overall ρ={overall['rho']:.3f} "
              f"(95% CI [{overall['ci95'][0]:.3f}, {overall['ci95'][1]:.3f}], "
              f"n={overall['n_channels']}, p={overall['p']:.4f})")
    else:
        print("[R7] no valid correlation computed")
    print(f"[R7] saved → {args.output}")


if __name__ == '__main__':
    main()
