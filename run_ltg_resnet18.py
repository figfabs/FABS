"""
Learn-to-Grow (LTG, Li 2019) port to Reduced ResNet-18 / Split-CIFAR-10 5x2 task-IL.

Faithful translation of /run/media/sotch/SharedBoy/Master Project/Masters-Project/ltg/learntogrow.py
from MLP/pMNIST to conv/CIFAR. Per-task two-phase: DARTS-style bilevel search over
{reuse existing block, add new block} per stage, then discrete retrain.

Usage:
    python run_ltg_resnet18.py --device cuda --tasks 5 --classes_per_task 2 \
        --search_epochs 5 --retrain_epochs 5 --backbone resnet18 \
        --max_params 3000000 --seed 42 \
        --tag ltg_seed42 --output results/ltg_seed42.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, time, random
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
from data.cifar10_tasks import build_task_splits


# -----------------------------
# Reduced ResNet-18 BasicBlock (matches cifar10-tests/baselines/run_baselines.py)
# -----------------------------
class BasicBlock(nn.Module):
    expansion = 1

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


def make_stage(in_c, out_c, stride):
    """Stage = 2 BasicBlocks, first with stride, second with stride=1."""
    return nn.Sequential(
        BasicBlock(in_c, out_c, stride),
        BasicBlock(out_c, out_c, 1),
    )


# -----------------------------
# SuperConv: pool of candidate stages per layer
# -----------------------------
class SuperConv(nn.Module):
    """Holds shared stem + per-stage candidate pools + per-task heads.
    Stages: 4 (analogous to LTG's 3 MLP layers). Each stage = 2 BasicBlocks.
    """
    def __init__(self, nf=20):
        super().__init__()
        self.nf = nf
        self.num_stages = 4
        self.stem = nn.Sequential(
            nn.Conv2d(3, nf, 3, padding=1, bias=False),
            nn.BatchNorm2d(nf),
            nn.ReLU(inplace=True),
        )
        # per-stage configs: (in_c, out_c, stride)
        self.stage_cfg = [
            (nf, nf, 1),
            (nf, nf*2, 2),
            (nf*2, nf*4, 2),
            (nf*4, nf*8, 2),
        ]
        self.candidates = nn.ModuleList([
            nn.ModuleList([make_stage(*self.stage_cfg[s])])
            for s in range(self.num_stages)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.heads = nn.ModuleList()  # per-task head

    def stage_count(self, s):
        return len(self.candidates[s])

    def add_candidate(self, s):
        in_c, out_c, stride = self.stage_cfg[s]
        block = make_stage(in_c, out_c, stride)
        self.candidates[s].append(block)
        return block

    def add_task_head(self, n_classes_per_task, device):
        head = nn.Linear(self.nf*8, n_classes_per_task).to(device)
        nn.init.kaiming_normal_(head.weight)
        nn.init.zeros_(head.bias)
        self.heads.append(head)
        return head

    def num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# -----------------------------
# SearchNet: DARTS-style soft selection
# -----------------------------
class SearchNet(nn.Module):
    def __init__(self, supernet: SuperConv, n_classes_per_task: int, device: str):
        super().__init__()
        self.S = supernet
        self.device = device
        self.n_classes = n_classes_per_task
        # task-specific new candidate per stage
        self.new_blocks = nn.ModuleList([
            make_stage(*supernet.stage_cfg[s]) for s in range(supernet.num_stages)
        ])
        # task-specific head
        self.task_head = nn.Linear(supernet.nf*8, n_classes_per_task).to(device)
        nn.init.kaiming_normal_(self.task_head.weight)
        nn.init.zeros_(self.task_head.bias)
        # alpha[s] = logits over (existing candidates + 1 new) at stage s
        self.alpha = nn.ParameterList([
            nn.Parameter(torch.zeros(supernet.stage_count(s) + 1, device=device))
            for s in range(supernet.num_stages)
        ])

    def forward(self, x):
        x = self.S.stem(x)
        for s in range(self.S.num_stages):
            w = F.softmax(self.alpha[s], dim=0)
            outs = []
            # existing candidates frozen during search
            with torch.no_grad():
                for block in self.S.candidates[s]:
                    outs.append(block(x))
            # new candidate trainable
            outs.append(self.new_blocks[s](x))
            x = sum(w[i] * outs[i] for i in range(len(outs)))
        x = self.S.pool(x).flatten(1)
        return self.task_head(x)

    @torch.no_grad()
    def discretize(self) -> List[Tuple[str, int]]:
        decisions = []
        for s in range(self.S.num_stages):
            sel = int(torch.argmax(self.alpha[s]).item())
            existing = self.S.stage_count(s)
            if sel < existing:
                decisions.append(("reuse", sel))
            else:
                decisions.append(("new", -1))
        return decisions


class TaskNet(nn.Module):
    """Concrete fixed-arch task network."""
    def __init__(self, stem, blocks, pool, head):
        super().__init__()
        self.stem = stem
        self.blocks = nn.ModuleList(blocks)
        self.pool = pool
        self.head = head

    def forward(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# -----------------------------
# Training utilities
# -----------------------------
@torch.no_grad()
def eval_tasknet(model, loader, K, tid, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        # For LTG: each TaskNet has its own K-class head. y is already in [0,K).
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def split_train_val(dataset, val_fraction=0.1, seed=0):
    n = len(dataset)
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    v = int(n * val_fraction)
    return Subset(dataset, idx[v:]), Subset(dataset, idx[:v])


def train_search(searchnet, train_loader, val_loader, epochs, lr_w, lr_alpha, wd, device):
    w_params = list(searchnet.new_blocks.parameters()) + list(searchnet.task_head.parameters())
    opt_w = torch.optim.SGD(w_params, lr=lr_w, momentum=0.9, weight_decay=wd)
    opt_a = torch.optim.Adam(searchnet.alpha.parameters(), lr=lr_alpha,
                             betas=(0.5, 0.999), weight_decay=0.0)
    searchnet.train()
    for _ in range(epochs):
        train_iter = iter(train_loader)
        val_iter = iter(val_loader)
        steps = min(len(train_loader), len(val_loader))
        for _ in range(steps):
            try:
                x_t, y_t = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader); x_t, y_t = next(train_iter)
            x_t, y_t = x_t.to(device), y_t.to(device)
            opt_w.zero_grad(set_to_none=True)
            loss_w = F.cross_entropy(searchnet(x_t), y_t)
            loss_w.backward()
            opt_w.step()
            try:
                x_v, y_v = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader); x_v, y_v = next(val_iter)
            x_v, y_v = x_v.to(device), y_v.to(device)
            opt_a.zero_grad(set_to_none=True)
            loss_a = F.cross_entropy(searchnet(x_v), y_v)
            loss_a.backward()
            opt_a.step()


def train_tasknet(model, loader, epochs, lr, wd, device, trainable_blocks):
    params = []
    for b in trainable_blocks:
        params.extend(b.parameters())
    params.extend(model.head.parameters())
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()


# -----------------------------
# Main
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--tasks', type=int, default=5)
    p.add_argument('--classes_per_task', type=int, default=2)
    p.add_argument('--search_epochs', type=int, default=5)
    p.add_argument('--retrain_epochs', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr_w', type=float, default=0.03)
    p.add_argument('--lr_alpha', type=float, default=3e-3)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--lr_retrain', type=float, default=0.03)
    p.add_argument('--max_params', type=int, default=3_000_000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_root', default='./data/cifar10')
    p.add_argument('--output', default='results/ltg_seed42.json')
    p.add_argument('--tag', default='ltg')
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
    print(f'Tasks: {args.tasks}x{args.classes_per_task}, search={args.search_epochs}ep, retrain={args.retrain_epochs}ep')

    tasks = build_task_splits(
        n_tasks=args.tasks,
        n_classes_per_task=args.classes_per_task,
        data_root=args.data_root,
    )
    K = args.classes_per_task

    supernet = SuperConv(nf=20).to(device)
    init_params = supernet.num_params()
    print(f'Initial params: {init_params:,}')

    task_models: List[TaskNet] = []
    decisions_per_task = []
    param_per_task = []
    R = []  # acc matrix

    start = time.time()

    for t, task in enumerate(tasks):
        # split train into train/val
        train_ds_full = task['train_dataset']
        train_sub, val_sub = split_train_val(train_ds_full, val_fraction=0.1, seed=args.seed + t)
        train_loader = DataLoader(train_sub, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_sub, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

        # Phase 1: search
        print(f'\n=== Task {t+1}/{args.tasks} classes={task["classes"]} ===')
        searchnet = SearchNet(supernet, K, device).to(device)
        train_search(searchnet, train_loader, val_loader,
                     args.search_epochs, args.lr_w, args.lr_alpha, args.wd, device)
        decisions = searchnet.discretize()
        decisions_per_task.append(decisions)
        print(f'  Decisions: {decisions}')

        # Phase 2: build discrete arch
        selected_blocks = []
        trainable_blocks = []
        for s, (kind, idx) in enumerate(decisions):
            if kind == "reuse":
                selected_blocks.append(supernet.candidates[s][idx])
            else:
                # add new block to supernet, copy from searchnet
                if supernet.num_params() >= args.max_params:
                    # cap reached: fall back to reuse cand 0
                    print(f'  [cap] stage {s} reuse cand 0 (params={supernet.num_params():,})')
                    selected_blocks.append(supernet.candidates[s][0])
                    decisions[s] = ("reuse", 0)
                else:
                    new_block = supernet.add_candidate(s).to(device)
                    new_block.load_state_dict(searchnet.new_blocks[s].state_dict())
                    selected_blocks.append(new_block)
                    trainable_blocks.append(new_block)

        head = supernet.add_task_head(K, device)
        head.load_state_dict(searchnet.task_head.state_dict())
        tasknet = TaskNet(supernet.stem, selected_blocks, supernet.pool, head).to(device)

        # Phase 3: retrain
        if trainable_blocks:
            train_tasknet(tasknet, train_loader, args.retrain_epochs,
                          args.lr_retrain, args.wd, device, trainable_blocks)
        else:
            # no new blocks; retrain head only
            train_tasknet(tasknet, train_loader, args.retrain_epochs,
                          args.lr_retrain, args.wd, device, [])

        task_models.append(tasknet)
        param_per_task.append(supernet.num_params())

        # Eval all tasks seen so far
        accs = []
        for k in range(t + 1):
            test_loader = tasks[k]['test_loader']
            acc_k = eval_tasknet(task_models[k], test_loader, K, k, device)
            accs.append(acc_k)
        R.append(accs)
        avg_acc = sum(accs) / len(accs)
        print(f'  [Eval] task accs: {[f"{a:.3f}" for a in accs]}  avg={avg_acc:.3f}')
        print(f'  [Model] params: {supernet.num_params():,}')

    wall = time.time() - start

    # Pad R to square matrix
    T = len(R)
    R_full = []
    for t in range(T):
        row = R[t] + [None] * (T - len(R[t]))
        R_full.append(row)

    R_final = R[-1]
    R_diag = [R[i][i] for i in range(T)]
    faa = float(np.mean(R_final))
    bwt = float(np.mean([R_final[i] - R_diag[i] for i in range(T - 1)])) if T > 1 else 0.0
    forgetting = 0.0
    if T > 1:
        f_terms = []
        for i in range(T - 1):
            col = [R[t][i] for t in range(i, T)]
            f_terms.append(max(col) - R_final[i])
        forgetting = float(np.mean(f_terms))

    final_params = supernet.num_params()
    peak_gpu = (torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == 'cuda' else 0.0

    out = {
        'tag': args.tag,
        'method': 'learn_to_grow',
        'backbone': 'resnet18_reduced_nf20',
        'seed': args.seed,
        'n_tasks': args.tasks,
        'classes_per_task': args.classes_per_task,
        'wall_sec': wall,
        'metrics': {
            'faa_til': faa,
            'bwt_til': bwt,
            'forgetting_til': forgetting,
            'R_matrix_til': R_full,
            'R_final_til': R_final,
        },
        'capacity': {
            'init_params': int(init_params),
            'final_params': int(final_params),
            'growth_ratio': final_params / max(init_params, 1),
            'param_per_task': [int(p) for p in param_per_task],
        },
        'efficiency': {
            'wall_sec': wall,
            'peak_gpu_mb': peak_gpu,
        },
        'decisions_per_task': [[(k, int(i)) for k, i in d] for d in decisions_per_task],
        'args': vars(args),
    }
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\n[LTG] FAA={faa:.4f} BWT={bwt:+.4f} growth={out["capacity"]["growth_ratio"]:.2f}x '
          f'wall={wall/60:.1f}min peak_gpu={peak_gpu:.0f}MB -> {args.output}')


if __name__ == '__main__':
    main()
