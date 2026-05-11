"""
End-to-end test: run FABS on 2 tasks with minimal budget.
Verifies the full pipeline works without crashes.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import multiprocessing
multiprocessing.set_start_method('fork', force=True)

import torch
import config

# Override config for speed
config.N_TASKS = 2
config.N_ITERS_PER_TASK = 3
config.EPOCHS_PER_ITER = 1
config.MAX_TASKS = 5
config.N_BATCHES_SPLIT = 1

from data.cifar10_tasks import build_task_splits
from fabs import FABS

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

tasks = build_task_splits(n_tasks=2, data_root='./data/cifar10')
assert len(tasks) == 2

fabs = FABS(device=device, n_tasks=2, n_classes_per_task=2, dim_hidden=32)
results = fabs.run(tasks)

assert 'task_results' in results
assert 'final_avg_acc' in results
assert len(results['task_results']) == 2

for tr in results['task_results']:
    print(f"  Task {tr['task_id']}: avg_acc={tr['avg_acc']:.3f}, params={tr['n_params']}")

print(f"Final avg acc: {results['final_avg_acc']:.3f}")
print("PASS: end-to-end smoke test")
