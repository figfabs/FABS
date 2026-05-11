"""
AdaXpert-lite port to Reduced ResNet-18 / Split-CIFAR-10 5x2 task-IL.

Skeptical port per Phase D plan. Drops:
- Horovod distributed training
- Supernet pretraining (SPOS)
- Mobile-block search space

Replaces with:
- Per-task: sample N candidate architectures (different layer4 widths)
- Train each briefly on training data, evaluate, pick best by val acc
- Use W2 gate (Wasserstein-2 Bures metric, AdaXpert paper sec 3.2) to skip
  search when distribution shift is small (epsilon threshold)

Usage:
    python run_adaxpert_resnet18.py --device cuda --tasks 5 --classes_per_task 2 \
        --n_candidates 4 --search_epochs 1 --retrain_epochs 5 \
        --w2_epsilon 1.0 --seed 42 --tag adaxpert_seed42 \
        --output results/adaxpert_seed42.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, time, random
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from data.cifar10_tasks import build_task_splits


# -----------------------------
# ResNet block + variable-width ResNet
# -----------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.short(x)
        return F.relu(out, inplace=True)


class VarWidthResNet(nn.Module):
    """ResNet-18 with controllable per-stage widths.
    widths: tuple of 4 ints, scaling each stage's nf.
    """
    def __init__(self, widths, n_total_classes):
        super().__init__()
        nf0 = widths[0]
        self.widths = widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, nf0, 3, padding=1, bias=False),
            nn.BatchNorm2d(nf0),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicBlock(nf0, widths[0], 1), BasicBlock(widths[0], widths[0], 1))
        self.layer2 = nn.Sequential(BasicBlock(widths[0], widths[1], 2), BasicBlock(widths[1], widths[1], 1))
        self.layer3 = nn.Sequential(BasicBlock(widths[1], widths[2], 2), BasicBlock(widths[2], widths[2], 1))
        self.layer4 = nn.Sequential(BasicBlock(widths[2], widths[3], 2), BasicBlock(widths[3], widths[3], 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(widths[3], n_total_classes)

    def features(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


# -----------------------------
# W2 (Bures) gate
# -----------------------------
@torch.no_grad()
def extract_features(model, loader, device, n_batches=5, max_dim=256):
    """Extract penultimate features for W2 distance computation."""
    feats = []
    model.eval()
    for i, (x, _) in enumerate(loader):
        if i >= n_batches: break
        x = x.to(device)
        f = model.features(x)
        # truncate or pad to max_dim for cross-arch comparability
        if f.shape[1] > max_dim:
            f = f[:, :max_dim]
        feats.append(f.cpu())
    return torch.cat(feats, dim=0)


def w2_bures(f1, f2):
    """Wasserstein-2 distance between Gaussian approximations using Bures metric."""
    if f1.shape[1] != f2.shape[1]:
        # truncate longer to shorter dim
        d = min(f1.shape[1], f2.shape[1])
        f1 = f1[:, :d]; f2 = f2[:, :d]
    mu1 = f1.mean(dim=0); mu2 = f2.mean(dim=0)
    c1 = torch.cov(f1.T) if f1.shape[0] > 1 else torch.eye(f1.shape[1])
    c2 = torch.cov(f2.T) if f2.shape[0] > 1 else torch.eye(f2.shape[1])
    mean_term = (mu1 - mu2).pow(2).sum().item()
    # Bures term: tr(C1) + tr(C2) - 2*tr((C1^.5 C2 C1^.5)^.5)
    # approx via trace of geometric mean
    e1 = torch.linalg.eigvalsh(c1).clamp(min=0)
    e2 = torch.linalg.eigvalsh(c2).clamp(min=0)
    bures = (e1.sum() + e2.sum() - 2 * (e1.sqrt() * e2.sqrt()).sum()).item()
    return float(np.sqrt(max(mean_term + bures, 0)))


# -----------------------------
# Architecture sampling
# -----------------------------
def sample_widths(base_nf=20, multiplier=None):
    """Sample architecture widths. Return (nf, 2nf, 4nf, 8nf) * multiplier."""
    if multiplier is None:
        multiplier = random.choice([0.75, 1.0, 1.25, 1.5])
    return tuple(max(8, int(base_nf * 2**i * multiplier)) for i in range(4))


# -----------------------------
# Train / eval
# -----------------------------
def train_briefly(model, loader, epochs, lr, wd, device, K, tid):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)[:, tid*K:(tid+1)*K]
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


@torch.no_grad()
def eval_task(model, loader, K, tid, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)[:, tid*K:(tid+1)*K]
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def transfer_weights(src_model, dst_model):
    """Copy overlap of weights from src to dst (different widths)."""
    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    for k in dst_sd:
        if k in src_sd:
            ssrc = src_sd[k]; sdst = dst_sd[k]
            slices = tuple(slice(0, min(s, d)) for s, d in zip(ssrc.shape, sdst.shape))
            dst_sd[k][slices] = ssrc[slices].to(dst_sd[k].device)
    dst_model.load_state_dict(dst_sd)


# -----------------------------
# Main
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--tasks', type=int, default=5)
    p.add_argument('--classes_per_task', type=int, default=2)
    p.add_argument('--n_candidates', type=int, default=4)
    p.add_argument('--search_epochs', type=int, default=1)
    p.add_argument('--retrain_epochs', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--w2_epsilon', type=float, default=1.0)
    p.add_argument('--max_params', type=int, default=3_000_000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_root', default='./data/cifar10')
    p.add_argument('--output', default='results/adaxpert_seed42.json')
    p.add_argument('--tag', default='adaxpert')
    return p.parse_args()


def main():
    args = parse_args()
    config.BATCH_SIZE = args.batch_size
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    print(f'Run: {args.tag} | device={device}')
    print(f'Tasks: {args.tasks}x{args.classes_per_task}, n_cand={args.n_candidates}, w2_eps={args.w2_epsilon}')

    tasks = build_task_splits(
        n_tasks=args.tasks,
        n_classes_per_task=args.classes_per_task,
        data_root=args.data_root,
    )
    K = args.classes_per_task

    # Initial arch: standard Reduced ResNet-18 nf=20
    current_widths = (20, 40, 80, 160)
    model = VarWidthResNet(current_widths, K * len(tasks)).to(device)
    init_params = sum(p.numel() for p in model.parameters())
    print(f'Initial params: {init_params:,} widths={current_widths}')

    R = []
    param_per_task = []
    arch_history = []
    prev_features: Optional[torch.Tensor] = None

    start = time.time()

    for t, task in enumerate(tasks):
        print(f'\n=== Task {t+1}/{args.tasks} classes={task["classes"]} ===')
        train_loader = task['train_loader']

        # W2 gate: compare features new vs prev task
        if t > 0 and prev_features is not None:
            new_features = extract_features(model, task['val_loader'], device)
            w2 = w2_bures(prev_features, new_features)
            print(f'  [W2] dist={w2:.3f} (eps={args.w2_epsilon})')
            do_search = w2 > args.w2_epsilon
        else:
            do_search = (t > 0)  # always search on tasks > 0

        # Architecture search
        if do_search and t > 0 and sum(p.numel() for p in model.parameters()) < args.max_params:
            print(f'  [Search] sampling {args.n_candidates} architectures...')
            best_arch = None; best_acc = -1; best_model = None
            current_arch_acc = eval_task(model, task['val_loader'], K, t, device)
            for c in range(args.n_candidates):
                # sample candidate
                mult = random.choice([1.0, 1.25, 1.5])
                cand_widths = tuple(max(w, int(current_widths[i] * mult)) for i, w in enumerate(current_widths))
                cand = VarWidthResNet(cand_widths, K * len(tasks)).to(device)
                # transfer weights from current
                transfer_weights(model, cand)
                # brief train
                train_briefly(cand, train_loader, args.search_epochs, args.lr, args.wd, device, K, t)
                acc = eval_task(cand, task['val_loader'], K, t, device)
                np_cand = sum(p.numel() for p in cand.parameters())
                print(f'    cand{c}: widths={cand_widths} params={np_cand:,} acc={acc:.3f}')
                if acc > best_acc and np_cand <= args.max_params:
                    best_acc = acc; best_arch = cand_widths; best_model = cand
            if best_model is not None and best_acc > current_arch_acc:
                print(f'  [Search] adopt {best_arch} acc={best_acc:.3f} > {current_arch_acc:.3f}')
                current_widths = best_arch
                model = best_model
            else:
                print(f'  [Search] keep {current_widths}, no improvement')
        elif t > 0:
            print(f'  [Sensor] no adaptation, skip search')

        # Retrain on full task data
        train_briefly(model, train_loader, args.retrain_epochs, args.lr, args.wd, device, K, t)

        # Snapshot features for next-task W2
        prev_features = extract_features(model, task['val_loader'], device)

        # Eval all
        accs = [eval_task(model, tasks[k]['test_loader'], K, k, device) for k in range(t + 1)]
        R.append(accs)
        n_params = sum(p.numel() for p in model.parameters())
        param_per_task.append(n_params)
        arch_history.append(current_widths)
        print(f'  [Eval] task accs: {[f"{a:.3f}" for a in accs]}  avg={sum(accs)/len(accs):.3f}')
        print(f'  [Model] widths={current_widths} params={n_params:,}')

    wall = time.time() - start
    T = len(R)
    R_full = [R[t] + [None]*(T - len(R[t])) for t in range(T)]
    R_final = R[-1]
    R_diag = [R[i][i] for i in range(T)]
    faa = float(np.mean(R_final))
    bwt = float(np.mean([R_final[i] - R_diag[i] for i in range(T-1)])) if T > 1 else 0.0
    forgetting = 0.0
    if T > 1:
        forgetting = float(np.mean([max(R[t][i] for t in range(i, T)) - R_final[i] for i in range(T-1)]))

    final_params = sum(p.numel() for p in model.parameters())
    peak_gpu = (torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == 'cuda' else 0.0

    out = {
        'tag': args.tag,
        'method': 'adaxpert_lite',
        'backbone': 'resnet18_var_width',
        'seed': args.seed,
        'n_tasks': args.tasks,
        'classes_per_task': args.classes_per_task,
        'wall_sec': wall,
        'metrics': {
            'faa_til': faa, 'bwt_til': bwt, 'forgetting_til': forgetting,
            'R_matrix_til': R_full, 'R_final_til': R_final,
        },
        'capacity': {
            'init_params': int(init_params),
            'final_params': int(final_params),
            'growth_ratio': final_params / max(init_params, 1),
            'param_per_task': [int(p) for p in param_per_task],
            'arch_history': [list(a) for a in arch_history],
        },
        'efficiency': {'wall_sec': wall, 'peak_gpu_mb': peak_gpu},
        'note': 'AdaXpert-lite: sample-then-evaluate arch search w/ W2 gate, no SPOS supernet pretraining',
        'args': vars(args),
    }
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\n[AdaXpert-lite] FAA={faa:.4f} BWT={bwt:+.4f} growth={out["capacity"]["growth_ratio"]:.2f}x '
          f'wall={wall/60:.1f}min peak_gpu={peak_gpu:.0f}MB -> {args.output}')


if __name__ == '__main__':
    main()
