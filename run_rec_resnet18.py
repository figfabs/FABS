"""
REC (Regularize-Expand-Compress) port to Reduced ResNet-18 / Split-CIFAR-10 5x2 task-IL.

Faithful adaptation per Phase C decision rule D4: expand/compress applied to
classifier head only (Linear), EWC regularization across full backbone.
This is documented as "REC-conv-adapted" — full conv expand/compress out of scope
since REC's L1-unstructured pruning machinery is designed for nn.Linear.

Usage:
    python run_rec_resnet18.py --device cuda --tasks 5 --classes_per_task 2 \
        --epochs_per_task 10 --backbone resnet18 \
        --ewc_lambda 1000 --expansion_factor 1.5 \
        --seed 42 --tag rec_seed42 --output results/rec_seed42.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, time, random
from typing import List, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from data.cifar10_tasks import build_task_splits


# -----------------------------
# Reduced ResNet-18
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


class ReducedResNet18(nn.Module):
    def __init__(self, n_total_classes, nf=20):
        super().__init__()
        self.nf = nf
        self.stem = nn.Sequential(
            nn.Conv2d(3, nf, 3, padding=1, bias=False),
            nn.BatchNorm2d(nf),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicBlock(nf, nf, 1), BasicBlock(nf, nf, 1))
        self.layer2 = nn.Sequential(BasicBlock(nf, nf*2, 2), BasicBlock(nf*2, nf*2, 1))
        self.layer3 = nn.Sequential(BasicBlock(nf*2, nf*4, 2), BasicBlock(nf*4, nf*4, 1))
        self.layer4 = nn.Sequential(BasicBlock(nf*4, nf*8, 2), BasicBlock(nf*8, nf*8, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(nf*8, n_total_classes)

    def features(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


# -----------------------------
# REC head expand/compress
# -----------------------------
def expand_head(model, expansion_factor):
    """Replace head with wider intermediate Linear layer.
    head: in -> n_total_classes  becomes  in -> hid -> n_total_classes
    """
    old_head = model.head
    in_f = old_head.in_features
    out_f = old_head.out_features
    hid = max(int(in_f * expansion_factor), out_f)
    new_block = nn.Sequential(
        nn.Linear(in_f, hid),
        nn.ReLU(inplace=True),
        nn.Linear(hid, out_f),
    ).to(old_head.weight.device)
    # init: zero so initial output matches if possible
    nn.init.kaiming_normal_(new_block[0].weight)
    nn.init.zeros_(new_block[0].bias)
    new_block[2].weight.data.zero_()
    new_block[2].bias.data = old_head.bias.data.clone()
    model.head = new_block
    return out_f


def compress_head(model, original_out_features, expansion_factor):
    """L1-prune intermediate Linear, rebuild as single Linear (in -> out_features)."""
    head = model.head
    if not isinstance(head, nn.Sequential):
        return  # already compressed
    fc1 = head[0]; fc2 = head[2]
    in_f = fc1.in_features
    out_f = fc2.out_features
    # keep top-k neurons in hidden layer by L1 magnitude across both fc1.out and fc2.in
    importance = fc1.weight.abs().sum(dim=1) + fc2.weight.abs().sum(dim=0)  # [hid]
    k = max(out_f, in_f)  # rough: keep enough for downstream
    k = min(k, fc1.out_features)
    top = torch.topk(importance, k=k).indices
    fc1_w = fc1.weight.data[top]; fc1_b = fc1.bias.data[top]
    fc2_w = fc2.weight.data[:, top]
    # now compose into single Linear: y = fc2_w (relu(fc1_w x + fc1_b)) + fc2.bias
    # Approximate: collapse via mean activation (assume bias adjusted). Use simple approach:
    # Build new Linear with w = fc2_w @ fc1_w  (linear approx, ignoring relu — REC paper uses similar)
    new_w = fc2_w @ fc1_w  # [out, in]
    new_b = fc2.bias.data.clone() + fc2_w @ fc1_b
    new_head = nn.Linear(in_f, out_f).to(fc1.weight.device)
    new_head.weight.data = new_w
    new_head.bias.data = new_b
    model.head = new_head


# -----------------------------
# EWC importance
# -----------------------------
def compute_fisher(model, loader, K, tid, device, n_batches=10):
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    count = 0
    for i, (x, y) in enumerate(loader):
        if i >= n_batches: break
        x, y = x.to(device), y.to(device)
        logits = model(x)[:, tid*K:(tid+1)*K]
        loss = F.cross_entropy(logits, y)
        model.zero_grad()
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
        count += 1
    if count > 0:
        for n in fisher:
            fisher[n] /= count
    return fisher


def ewc_loss(model, fisher_list, theta_list, lam):
    """Sum of EWC penalties from all prior tasks. Skip params not in fisher (e.g., grown head)."""
    loss = torch.zeros((), device=next(model.parameters()).device)
    for fisher, theta in zip(fisher_list, theta_list):
        for n, p in model.named_parameters():
            if n in fisher and p.shape == theta[n].shape:
                loss = loss + (fisher[n] * (p - theta[n].to(p.device)) ** 2).sum()
    return lam * loss


# -----------------------------
# Eval (Task-IL slice)
# -----------------------------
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


# -----------------------------
# Main
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--tasks', type=int, default=5)
    p.add_argument('--classes_per_task', type=int, default=2)
    p.add_argument('--epochs_per_task', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--ewc_lambda', type=float, default=1000.0)
    p.add_argument('--expansion_factor', type=float, default=1.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_root', default='./data/cifar10')
    p.add_argument('--output', default='results/rec_seed42.json')
    p.add_argument('--tag', default='rec')
    p.add_argument('--grad_clip', type=float, default=1.0)
    return p.parse_args()


def main():
    args = parse_args()
    config.BATCH_SIZE = args.batch_size
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f'Run: {args.tag} | device={device}')
    print(f'Tasks: {args.tasks}x{args.classes_per_task}, epochs={args.epochs_per_task}, ewc_lam={args.ewc_lambda}, exp_factor={args.expansion_factor}')

    tasks = build_task_splits(
        n_tasks=args.tasks,
        n_classes_per_task=args.classes_per_task,
        data_root=args.data_root,
    )
    K = args.classes_per_task

    model = ReducedResNet18(K * len(tasks)).to(device)
    init_params = sum(p.numel() for p in model.parameters())
    print(f'Initial params: {init_params:,}')

    fisher_list: List[Dict[str, torch.Tensor]] = []
    theta_list: List[Dict[str, torch.Tensor]] = []
    R = []
    param_per_task = []

    start = time.time()

    for t, task in enumerate(tasks):
        print(f'\n=== Task {t+1}/{args.tasks} classes={task["classes"]} ===')
        train_loader = task['train_loader']

        # Phase 1: Expand head
        if t > 0:
            old_out = expand_head(model, args.expansion_factor)
            print(f'  [Expand] head expanded, params={sum(p.numel() for p in model.parameters()):,}')

        # Phase 2: Train with EWC
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
        model.train()
        for _ in range(args.epochs_per_task):
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)[:, t*K:(t+1)*K]
                loss = F.cross_entropy(logits, y)
                if fisher_list:
                    loss = loss + ewc_loss(model, fisher_list, theta_list, args.ewc_lambda)
                opt.zero_grad()
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

        # Phase 3: Compress head back
        if t > 0:
            compress_head(model, old_out, args.expansion_factor)
            print(f'  [Compress] head compressed, params={sum(p.numel() for p in model.parameters()):,}')

        # Phase 4: Snapshot Fisher + theta for next task's EWC
        fisher = compute_fisher(model, train_loader, K, t, device, n_batches=10)
        theta = {n: p.detach().clone() for n, p in model.named_parameters()}
        fisher_list.append(fisher)
        theta_list.append(theta)
        n_params = sum(p.numel() for p in model.parameters())
        param_per_task.append(n_params)

        # Eval all tasks seen
        accs = [eval_task(model, tasks[k]['test_loader'], K, k, device) for k in range(t + 1)]
        R.append(accs)
        print(f'  [Eval] task accs: {[f"{a:.3f}" for a in accs]}  avg={sum(accs)/len(accs):.3f}')
        print(f'  [Model] params: {n_params:,}')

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
        'method': 'rec_conv_adapted',
        'backbone': 'resnet18_reduced_nf20',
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
        },
        'efficiency': {'wall_sec': wall, 'peak_gpu_mb': peak_gpu},
        'note': 'REC-conv-adapted: expand/compress applied to head only, EWC across full backbone',
        'args': vars(args),
    }
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\n[REC] FAA={faa:.4f} BWT={bwt:+.4f} growth={out["capacity"]["growth_ratio"]:.2f}x '
          f'wall={wall/60:.1f}min peak_gpu={peak_gpu:.0f}MB -> {args.output}')


if __name__ == '__main__':
    main()
