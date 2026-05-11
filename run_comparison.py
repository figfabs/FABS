"""
Run FABS + baselines on CIFAR-10, output comparison table.

Usage:
    python run_comparison.py --device cuda
    python run_comparison.py --device cpu --tasks 3  # quick test
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import multiprocessing
multiprocessing.set_start_method('fork', force=True)

import argparse
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime

import config
from data.cifar10_tasks import build_task_splits


def run_fabs(tasks, device, n_tasks, run_dir):
    from fabs import FABS
    fabs = FABS(device=device, n_tasks=n_tasks, n_classes_per_task=config.N_CLASSES_PER_TASK,
                dim_hidden=config.DIM_HIDDEN, log_dir=f'{run_dir}/fabs')
    results = fabs.run(tasks)

    # Build accuracy matrix from per-task results
    accuracy_matrix = []
    for tr in results['task_results']:
        row = list(tr['task_accs']) + [0.0] * (n_tasks - len(tr['task_accs']))
        accuracy_matrix.append(row)

    T = len(accuracy_matrix)
    final_accs = accuracy_matrix[-1][:T]
    bwt = sum(final_accs[i] - accuracy_matrix[i][i] for i in range(T-1)) / max(T-1, 1) if T > 1 else 0.0
    forgetting = 0.0
    if T > 1:
        for i in range(T-1):
            best = max(accuracy_matrix[t][i] for t in range(T))
            forgetting += best - final_accs[i]
        forgetting /= (T - 1)

    return results['final_avg_acc'], results['task_results'], {
        'accuracy_matrix': accuracy_matrix,
        'final_accs': final_accs,
        'bwt': bwt,
        'forgetting': forgetting,
    }


def run_baseline(tasks, device, method, n_tasks, run_dir):
    from baselines import build_baseline_model, EWCBaseline, FixedArchBaseline

    writer = SummaryWriter(log_dir=f'{run_dir}/{method}')
    model = build_baseline_model(config.N_CLASSES_PER_TASK, device)
    baseline = EWCBaseline(model, device) if method == 'ewc' else FixedArchBaseline(model, device)
    n_params = sum(p.numel() for p in model.parameters())

    accuracy_matrix = []  # [task_trained_on][task_evaluated_on]
    task_results = []

    for task_id, task_data in tqdm(enumerate(tasks), total=len(tasks),
                                   desc=f'{method.upper()} Tasks', unit='task'):
        task_start = time.time()
        if task_id > 0:
            old_linear = model[-1]
            new_out = old_linear.out_features + config.N_CLASSES_PER_TASK
            new_linear = nn.Linear(old_linear.in_features, new_out).to(device)
            with torch.no_grad():
                new_linear.weight[:old_linear.out_features] = old_linear.weight
                new_linear.bias[:old_linear.out_features] = old_linear.bias
            model[-1] = new_linear
            from torch.optim import SGD
            baseline.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
            n_params = sum(p.numel() for p in model.parameters())
            if isinstance(baseline, EWCBaseline) and baseline.fisher:
                new_fisher = {}
                new_optima = {}
                for n, p in model.named_parameters():
                    if n in baseline.fisher:
                        old_f = baseline.fisher[n]
                        if old_f.shape == p.shape:
                            new_fisher[n] = old_f
                            new_optima[n] = baseline.optima[n]
                        else:
                            padded_f = torch.zeros_like(p)
                            padded_o = p.data.clone()
                            slices = tuple(slice(0, s) for s in old_f.shape)
                            padded_f[slices] = old_f
                            padded_o[slices] = baseline.optima[n]
                            new_fisher[n] = padded_f
                            new_optima[n] = padded_o
                baseline.fisher = new_fisher
                baseline.optima = new_optima

        n_epochs = config.N_ITERS_PER_TASK * config.EPOCHS_PER_ITER  # match FABS budget
        baseline.train_task(task_data, n_epochs=n_epochs, writer=writer, task_id=task_id)
        if isinstance(baseline, EWCBaseline):
            baseline.compute_fisher(task_data['train_loader'], task_id=task_id)

        task_accs = []
        for prev_id in range(task_id + 1):
            acc = baseline.eval_task(tasks[prev_id], task_id=prev_id)
            task_accs.append(acc)
        accuracy_matrix.append(task_accs + [0.0] * (n_tasks - task_id - 1))

        avg_acc = sum(task_accs) / len(task_accs)
        writer.add_scalar('eval/avg_accuracy', avg_acc, task_id)
        writer.add_scalar('eval/params', n_params, task_id)
        for i, a in enumerate(task_accs):
            writer.add_scalar(f'eval/task{i}_acc', a, task_id)

        task_elapsed = time.time() - task_start
        writer.add_scalar('eval/task_time', task_elapsed, task_id)

        task_results.append({
            'task_id': task_id,
            'classes': task_data['classes'],
            'task_accs': task_accs,
            'avg_acc': avg_acc,
            'n_params': n_params,
            'train_time': task_elapsed,
        })

    avg_inc = sum(sum(a) / len(a) for a in accuracy_matrix) / len(accuracy_matrix)
    writer.close()

    # Compute forgetting and BWT
    T = len(accuracy_matrix)
    final_accs = accuracy_matrix[-1][:T]
    bwt = sum(final_accs[i] - accuracy_matrix[i][i] for i in range(T-1)) / max(T-1, 1) if T > 1 else 0.0
    forgetting = 0.0
    if T > 1:
        for i in range(T-1):
            best = max(accuracy_matrix[t][i] for t in range(T))
            forgetting += best - final_accs[i]
        forgetting /= (T - 1)

    return avg_inc, task_results, {
        'accuracy_matrix': accuracy_matrix,
        'final_accs': final_accs,
        'bwt': bwt,
        'forgetting': forgetting,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tasks', type=int, default=config.N_TASKS)
    parser.add_argument('--seed', type=int, default=config.DATA_SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Timestamped run directory for TensorBoard
    run_dir = f'runs/{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    print(f"TensorBoard logs: {run_dir}/")

    tasks = build_task_splits(n_tasks=args.tasks, data_root='./data/cifar10')

    results = {}

    for method_name, run_fn in [
        ('fixed', lambda: run_baseline(tasks, device, 'fixed', args.tasks, run_dir)),
        ('ewc',   lambda: run_baseline(tasks, device, 'ewc', args.tasks, run_dir)),
        ('fabs',  lambda: run_fabs(tasks, device, args.tasks, run_dir)),
    ]:
        print(f"\n{'='*50}")
        print(f"  Running: {method_name.upper()}")
        print(f"{'='*50}")
        start = time.time()
        try:
            avg_acc, task_details, extra = run_fn()
            elapsed = time.time() - start
            results[method_name] = {
                'avg_accuracy': avg_acc,
                'time': elapsed,
                'status': 'ok',
                'task_results': task_details,
            }
            if isinstance(extra, dict):
                results[method_name].update(extra)
            print(f"  {method_name}: avg_acc={avg_acc:.4f}, time={elapsed:.1f}s")
        except Exception as e:
            import traceback
            traceback.print_exc()
            elapsed = time.time() - start
            results[method_name] = {'status': 'error', 'error': str(e), 'time': elapsed}
            print(f"  {method_name}: ERROR - {e}")

    # Summary table
    print(f"\n{'='*60}")
    print(f"{'Method':<10} {'Avg Acc':>8} {'BWT':>8} {'Forget':>8} {'Params':>8} {'Time':>8}")
    print(f"{'-'*54}")
    for name, r in results.items():
        if r['status'] == 'ok':
            bwt = r.get('bwt', 0)
            fgt = r.get('forgetting', 0)
            tr = r.get('task_results', [{}])
            params = tr[-1].get('n_params', '?') if tr else '?'
            print(f"{name:<10} {r['avg_accuracy']*100:>7.1f}% {bwt*100:>7.1f}% {fgt*100:>7.1f}% {params:>8} {r['time']:>7.1f}s")
        else:
            print(f"{name:<10} {'---':>8} {'---':>8} {'---':>8} {'---':>8} {r['time']:>7.1f}s")

    # Per-task final accuracy table
    print(f"\n{'='*60}")
    print("Per-task final accuracy:")
    print(f"{'Task':<6}", end='')
    for name in results:
        if results[name]['status'] == 'ok':
            print(f" {name:>10}", end='')
    print()
    for t in range(args.tasks):
        print(f"  {t:<4}", end='')
        for name in results:
            if results[name]['status'] == 'ok':
                tr = results[name].get('task_results', [])
                if tr and t < len(tr[-1].get('task_accs', [])):
                    acc = tr[-1]['task_accs'][t]
                    print(f" {acc*100:>9.1f}%", end='')
                else:
                    print(f" {'---':>10}", end='')
        print()

    os.makedirs('results', exist_ok=True)
    with open('results/comparison.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/comparison.json")
    print(f"TensorBoard: tensorboard --logdir {run_dir}")


if __name__ == '__main__':
    main()
