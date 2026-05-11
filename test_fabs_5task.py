"""Isolate FABS 5-task channel mismatch test."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import random
import numpy as np
import torch
import config

config.N_ITERS_PER_TASK = 2
config.EPOCHS_PER_ITER = 1
config.DIM_HIDDEN = 16

from data.cifar10_tasks import build_task_splits
from fabs import FABS


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[device] {device}')
    tasks = build_task_splits(n_tasks=5, data_root='./data/cifar10')
    fabs = FABS(device=device, n_tasks=5,
                n_classes_per_task=config.N_CLASSES_PER_TASK,
                dim_hidden=config.DIM_HIDDEN, log_dir='runs/fabs5_probe')
    results = fabs.run(tasks)
    print('OK final_avg_acc', results['final_avg_acc'])
    ti, ci = fabs._evaluate_all_dual(tasks)
    ti_faa = sum(ti) / len(ti)
    ci_faa = sum(ci) / len(ci)
    print(f'[Dual] Task-IL FAA={ti_faa:.4f} Class-IL FAA={ci_faa:.4f} gap={ti_faa-ci_faa:.4f}')
    print(f'[Dual] Task-IL  accs={[f"{a:.3f}" for a in ti]}')
    print(f'[Dual] Class-IL accs={[f"{a:.3f}" for a in ci]}')


if __name__ == '__main__':
    main()
