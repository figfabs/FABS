"""
Baseline comparisons for FABS.

Usage:
    python baselines.py --method ewc --tasks 20 --seed 42
    python baselines.py --method fixed --tasks 20 --seed 42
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
import torch.nn as nn
from torch.optim import SGD
from typing import List, Dict

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import config
from data.cifar10_tasks import build_task_splits


class EWCBaseline:
    """Elastic Weight Consolidation baseline."""

    def __init__(self, model: nn.Module, device, ewc_lambda: float = 400.0):
        self.model = model
        self.device = device
        self.ewc_lambda = ewc_lambda
        self.fisher: Dict[str, torch.Tensor] = {}
        self.optima: Dict[str, torch.Tensor] = {}
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    def compute_fisher(self, loader, n_batches=50, task_id: int = 0,
                       n_classes_per_task: int = config.N_CLASSES_PER_TASK):
        """Compute diagonal Fisher information."""
        self.model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        start = task_id * n_classes_per_task
        end = start + n_classes_per_task

        for i, (x, y) in enumerate(loader):
            if i >= n_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            self.model.zero_grad()
            out = self.model(x)
            task_out = out[:, start:min(end, out.shape[1])]
            loss = self.criterion(task_out, y)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data ** 2

        for n in fisher:
            fisher[n] /= max(n_batches, 1)

        # Accumulate Fisher across tasks (Online EWC): F_total = Σ F_t
        # This preserves protection for earlier tasks' important weights.
        if self.fisher:
            for n in fisher:
                if n in self.fisher:
                    # Old Fisher may be smaller if layer grew; only add overlapping region
                    old_f = self.fisher[n]
                    slices = tuple(slice(0, min(a, b)) for a, b in zip(fisher[n].shape, old_f.shape))
                    fisher[n][slices] += old_f[slices]
        self.fisher = fisher
        self.optima = {n: p.data.clone() for n, p in self.model.named_parameters() if p.requires_grad}
        self.model.train()

    def ewc_loss(self):
        """EWC regularization term."""
        if not self.fisher:
            return torch.tensor(0.0, device=self.device)
        loss = torch.tensor(0.0, device=self.device)
        for n, p in self.model.named_parameters():
            if n in self.fisher:
                f = self.fisher[n]
                o = self.optima[n]
                # After grow_output, params may be larger than saved Fisher/optima.
                # Only penalize the overlapping region across all three tensors.
                slices = tuple(slice(0, min(a, b, c)) for a, b, c in zip(p.shape, f.shape, o.shape))
                loss += (f[slices] * (p[slices] - o[slices]) ** 2).sum()
        return self.ewc_lambda / 2.0 * loss

    def train_task(self, task_data: dict, n_epochs: int = 10, writer=None, task_id: int = 0,
                   n_classes_per_task: int = config.N_CLASSES_PER_TASK):
        train_loader = task_data['train_loader']
        start_cls = task_id * n_classes_per_task
        end_cls = start_cls + n_classes_per_task
        self.model.train()
        pbar = tqdm(range(n_epochs), desc=f'EWC task {task_id}', leave=False, unit='ep')
        for epoch in pbar:
            epoch_loss = 0.0
            n = 0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                end_clamp = min(end_cls, out.shape[1])
                task_out = out[:, start_cls:end_clamp]
                loss = self.criterion(task_out, y) + self.ewc_loss()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                n += 1
            avg_loss = epoch_loss / max(n, 1)
            pbar.set_postfix(loss=f'{avg_loss:.3f}')
            if writer is not None:
                global_ep = task_id * n_epochs + epoch
                writer.add_scalar('ewc/loss', avg_loss, global_ep)
        pbar.close()

    def eval_task(self, task_data: dict, task_id: int = 0,
                  n_classes_per_task: int = config.N_CLASSES_PER_TASK) -> float:
        self.model.eval()
        correct = total = 0
        start = task_id * n_classes_per_task
        end = start + n_classes_per_task
        with torch.no_grad():
            for x, y in task_data['test_loader']:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                end_clamp = min(end, logits.shape[1])
                task_logits = logits[:, start:end_clamp]
                preds = task_logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        self.model.train()
        return correct / max(total, 1)


class FixedArchBaseline:
    """Simple fixed-architecture SGD baseline (no CL mechanism)."""

    def __init__(self, model: nn.Module, device):
        self.model = model
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    def train_task(self, task_data: dict, n_epochs: int = 10, writer=None, task_id: int = 0,
                   n_classes_per_task: int = config.N_CLASSES_PER_TASK):
        train_loader = task_data['train_loader']
        start_cls = task_id * n_classes_per_task
        end_cls = start_cls + n_classes_per_task
        self.model.train()
        pbar = tqdm(range(n_epochs), desc=f'Fixed task {task_id}', leave=False, unit='ep')
        for epoch in pbar:
            epoch_loss = 0.0
            n = 0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                end_clamp = min(end_cls, out.shape[1])
                task_out = out[:, start_cls:end_clamp]
                loss = self.criterion(task_out, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                n += 1
            avg_loss = epoch_loss / max(n, 1)
            pbar.set_postfix(loss=f'{avg_loss:.3f}')
            if writer is not None:
                global_ep = task_id * n_epochs + epoch
                writer.add_scalar('fixed/loss', avg_loss, global_ep)
        pbar.close()

    def eval_task(self, task_data: dict, task_id: int = 0,
                  n_classes_per_task: int = config.N_CLASSES_PER_TASK) -> float:
        self.model.eval()
        correct = total = 0
        start = task_id * n_classes_per_task
        end = start + n_classes_per_task
        with torch.no_grad():
            for x, y in task_data['test_loader']:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                end_clamp = min(end, logits.shape[1])
                task_logits = logits[:, start:end_clamp]
                preds = task_logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        self.model.train()
        return correct / max(total, 1)


def build_baseline_model(n_classes: int, device) -> nn.Module:
    """Small CNN matching FABS backbone scale for fair comparison."""
    layers = [
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, n_classes),
    ]
    return nn.Sequential(*layers).to(device)


def parse_args():
    parser = argparse.ArgumentParser(description='FABS baseline comparison')
    parser.add_argument('--method', type=str, choices=['ewc', 'fixed'], default='ewc',
                        help='Baseline method to run')
    parser.add_argument('--tasks', type=int, default=config.N_TASKS,
                        help='Number of tasks to train on')
    parser.add_argument('--iters_per_task', type=int, default=config.N_ITERS_PER_TASK,
                        help='Number of iterations per task (used for consistency)')
    parser.add_argument('--seed', type=int, default=config.DATA_SEED,
                        help='Random seed')
    parser.add_argument('--data_root', type=str, default='./data/cifar10',
                        help='Path to CIFAR-10 data root')
    parser.add_argument('--output', type=str, default='results/baseline_results.json',
                        help='Output path for results JSON')
    return parser.parse_args()


def main():
    args = parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")
    print(f"Method: {args.method}")

    # Build tasks
    tasks = build_task_splits(n_tasks=args.tasks, data_root=args.data_root)

    # Build model and baseline
    model = build_baseline_model(config.N_CLASSES_PER_TASK, device)
    baseline = EWCBaseline(model, device) if args.method == 'ewc' else FixedArchBaseline(model, device)

    writer = SummaryWriter(log_dir=f'runs/baseline_{args.method}')
    all_accuracies: List[List[float]] = []
    start = time.time()

    for task_id, task_data in tqdm(enumerate(tasks), total=len(tasks),
                                   desc=f'{args.method.upper()} Tasks', unit='task'):

        # Grow output head for task_id > 0
        if task_id > 0:
            old_linear = model[-1]  # type: ignore
            new_out = old_linear.out_features + config.N_CLASSES_PER_TASK
            new_linear = nn.Linear(old_linear.in_features, new_out).to(device)
            with torch.no_grad():
                new_linear.weight[:old_linear.out_features] = old_linear.weight
                new_linear.bias[:old_linear.out_features] = old_linear.bias
            model[-1] = new_linear  # type: ignore
            # Rebuild optimizer after growing
            if isinstance(baseline, EWCBaseline):
                baseline.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
            else:
                baseline.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

        baseline.train_task(task_data, n_epochs=5, writer=writer, task_id=task_id)

        if isinstance(baseline, EWCBaseline):
            baseline.compute_fisher(task_data['train_loader'], task_id=task_id)

        # Evaluate on all tasks seen so far
        task_accs = []
        for prev_id in range(task_id + 1):
            acc = baseline.eval_task(tasks[prev_id], task_id=prev_id)
            task_accs.append(acc)

        all_accuracies.append(task_accs)
        avg_acc = sum(task_accs) / len(task_accs)

        writer.add_scalar('eval/avg_accuracy', avg_acc, task_id)
        for i, acc in enumerate(task_accs):
            writer.add_scalar(f'eval/task{i}_acc', acc, task_id)

    # Final average incremental accuracy
    avg_incremental = sum(
        sum(accs) / len(accs) for accs in all_accuracies
    ) / len(all_accuracies)

    elapsed = time.time() - start
    print(f"\nFinal Average Incremental Accuracy: {avg_incremental:.4f}")
    print(f"Total time: {elapsed:.1f}s")

    # Save results
    results = {
        'method': args.method,
        'all_accuracies': all_accuracies,
        'avg_incremental_accuracy': avg_incremental,
        'total_time': elapsed,
        'args': vars(args),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")
    writer.close()


if __name__ == '__main__':
    main()
