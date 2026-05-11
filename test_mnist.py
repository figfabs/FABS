"""
Quick FABS test on Permuted MNIST. Much faster than CIFAR-10.

Usage:
    python test_mnist.py --tasks 3
    python test_mnist.py --tasks 3 --stage1  # with gradient-balanced replay
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import time
import random
import numpy as np
import torch

import config

# Pre-parse --fast so config overrides land BEFORE fabs import
# (ContinualLearner captures config values in default args at import time)
_FAST = '--fast' in sys.argv

config.N_CLASSES_PER_TASK = 10
if _FAST:
    config.N_ITERS_PER_TASK = 2
    config.EPOCHS_PER_ITER = 1
    config.DIM_HIDDEN = 16
else:
    config.N_ITERS_PER_TASK = 5
    config.EPOCHS_PER_ITER = 2

from data.mnist_tasks import build_permuted_mnist
from fabs import FABS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fast', action='store_true',
                        help='Shrink iters/epochs/hidden for sub-minute smoke')
    parser.add_argument('--device', type=str, default=None,
                        help='cuda | cpu | auto (default auto)')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.device in (None, 'auto'):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'[device] {device}')
    n_classes = 10

    tasks = build_permuted_mnist(n_tasks=args.tasks, data_root='./data/mnist',
                                 n_classes_per_task=n_classes)

    fabs = FABS(device=device, n_tasks=args.tasks,
                n_classes_per_task=n_classes,
                dim_hidden=config.DIM_HIDDEN,
                log_dir=f'runs/mnist_test')

    start = time.time()
    results = fabs.run(tasks)
    elapsed = time.time() - start

    print(f'\n{"="*50}')
    print(f'Permuted MNIST — {args.tasks} tasks, {elapsed:.1f}s')
    print(f'Avg Incremental Accuracy: {results["final_avg_acc"]:.4f}')
    for tr in results['task_results']:
        accs_str = ', '.join(f'T{i}={a:.3f}' for i, a in enumerate(tr['task_accs']))
        print(f'  After task {tr["task_id"]}: {accs_str} | params={tr["n_params"]}')

    ti, ci = fabs._evaluate_all_dual(tasks)
    ti_faa = sum(ti) / len(ti)
    ci_faa = sum(ci) / len(ci)
    print(f'\n[Dual eval] Task-IL FAA = {ti_faa:.4f}  accs={[f"{a:.3f}" for a in ti]}')
    print(f'[Dual eval] Class-IL FAA = {ci_faa:.4f}  accs={[f"{a:.3f}" for a in ci]}')
    print(f'[Dual eval] Gap = {ti_faa - ci_faa:.4f}')


if __name__ == '__main__':
    main()
