"""
FABS ablation study: compare individual components and their combinations.

Runs all methods on the same Permuted MNIST tasks with the same CNN architecture.

Ablations:
  fixed    — SGD baseline, no CL mechanism
  ewc      — Elastic Weight Consolidation
  firefly  — Firefly neuron splitting only (always split, no controller)
  bns      — BNS controller only (action selection, no splitting)
  adaxpert — AdaXpert Wasserstein gate only (decides adapt vs fine-tune, no splits)
  fabs     — Full FABS (controller + Firefly + Wasserstein gate)

Note on AdaXpert standalone: The Wasserstein gate decides whether to run full
architecture search or just fine-tune. Without Firefly splits, "adapt" has no
structural changes to make, so it degenerates to fine-tuning either way. Its
value is as a decision layer on top of other components, not as an independent
anti-forgetting mechanism. We include it for completeness.

Usage:
    python run_ablations.py --tasks 3 --methods all
    python run_ablations.py --tasks 3 --methods fixed,ewc,fabs
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD
from tqdm import tqdm

import config

# Override config for fast iteration
config.N_CLASSES_PER_TASK = 10
config.N_ITERS_PER_TASK = 5
config.EPOCHS_PER_ITER = 2

from data.mnist_tasks import build_permuted_mnist
from fabs import FABS
from fabs.network import FABSNet
from baselines import EWCBaseline, FixedArchBaseline, build_baseline_model


# ============================================================================
# Shared evaluation
# ============================================================================

def eval_task(model, loader, task_id, n_classes_per_task, device):
    """Evaluate accuracy on a single task's test set."""
    model.eval()
    correct = total = 0
    start = task_id * n_classes_per_task
    end = start + n_classes_per_task
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            end_clamp = min(end, logits.shape[1])
            task_logits = logits[:, start:end_clamp]
            preds = task_logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def eval_all_tasks(model, tasks, n_classes_per_task, device):
    """Evaluate on all tasks, return list of accuracies."""
    return [eval_task(model, t['test_loader'], t['task_id'], n_classes_per_task, device)
            for t in tasks]


def compute_metrics(acc_matrix):
    """Compute avg accuracy, BWT, and forgetting from accuracy matrix."""
    T = len(acc_matrix)
    final_accs = acc_matrix[-1]
    avg_acc = sum(final_accs) / len(final_accs)

    bwt = 0.0
    if T > 1:
        bwt = sum(acc_matrix[-1][i] - acc_matrix[i][i]
                  for i in range(T - 1) if i < len(acc_matrix[i])) / (T - 1)

    forgetting = 0.0
    if T > 1:
        for i in range(T - 1):
            best = max(acc_matrix[t][i] for t in range(i, T) if i < len(acc_matrix[t]))
            forgetting += best - acc_matrix[-1][i]
        forgetting /= (T - 1)

    return {
        'avg_accuracy': avg_acc,
        'backward_transfer': bwt,
        'forgetting': forgetting,
        'final_accs': final_accs,
    }


# ============================================================================
# Method: Fixed baseline
# ============================================================================

def run_fixed(tasks, device, n_classes_per_task, n_epochs):
    model = build_baseline_model(n_classes_per_task, device)
    baseline = FixedArchBaseline(model, device)
    acc_matrix = []

    for task_data in tqdm(tasks, desc='Fixed', unit='task'):
        task_id = task_data['task_id']
        if task_id > 0:
            old_linear = model[-1]
            new_out = old_linear.out_features + n_classes_per_task
            new_linear = nn.Linear(old_linear.in_features, new_out).to(device)
            with torch.no_grad():
                new_linear.weight[:old_linear.out_features] = old_linear.weight
                new_linear.bias[:old_linear.out_features] = old_linear.bias
            model[-1] = new_linear
            baseline.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

        baseline.train_task(task_data, n_epochs=n_epochs, task_id=task_id,
                           n_classes_per_task=n_classes_per_task)
        accs = eval_all_tasks(model, tasks[:task_id + 1], n_classes_per_task, device)
        acc_matrix.append(accs)

    return acc_matrix, sum(p.numel() for p in model.parameters())


# ============================================================================
# Method: EWC
# ============================================================================

def run_ewc(tasks, device, n_classes_per_task, n_epochs):
    model = build_baseline_model(n_classes_per_task, device)
    baseline = EWCBaseline(model, device, ewc_lambda=400.0)
    acc_matrix = []

    for task_data in tqdm(tasks, desc='EWC', unit='task'):
        task_id = task_data['task_id']
        if task_id > 0:
            old_linear = model[-1]
            new_out = old_linear.out_features + n_classes_per_task
            new_linear = nn.Linear(old_linear.in_features, new_out).to(device)
            with torch.no_grad():
                new_linear.weight[:old_linear.out_features] = old_linear.weight
                new_linear.bias[:old_linear.out_features] = old_linear.bias
            model[-1] = new_linear
            baseline.optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

        baseline.train_task(task_data, n_epochs=n_epochs, task_id=task_id,
                           n_classes_per_task=n_classes_per_task)
        baseline.compute_fisher(task_data['train_loader'], task_id=task_id,
                               n_classes_per_task=n_classes_per_task)
        accs = eval_all_tasks(model, tasks[:task_id + 1], n_classes_per_task, device)
        acc_matrix.append(accs)

    return acc_matrix, sum(p.numel() for p in model.parameters())


# ============================================================================
# Method: Firefly-only (always split, no controller, no gate)
# ============================================================================

def run_firefly_only(tasks, device, n_classes_per_task, n_epochs):
    """Firefly splitting + fine-tuning. No RL controller, no Wasserstein gate."""
    model = FABSNet(
        n_classes=n_classes_per_task, device=device,
        dim_hidden=config.DIM_HIDDEN, grow_ratio=config.GROW_RATIO,
    ).to(device)
    acc_matrix = []

    for task_data in tqdm(tasks, desc='Firefly', unit='task'):
        task_id = task_data['task_id']
        if task_id > 0:
            model.grow_output(n_classes_per_task)

        # Always split (except task 0)
        if task_id > 0:
            split_info = model.split('fireflyn', task_data['train_dataset'], config.N_BATCHES_SPLIT)
            model.freeze_non_split_channels(split_info)
            model.create_optimizer()

        # Fine-tune (only split/new neurons are trainable via gradient masking)
        K = n_classes_per_task
        start = task_id * K
        end = start + K
        criterion = model.criterion

        for epoch in range(n_epochs):
            model.train()
            for x, y in task_data['train_loader']:
                x, y = x.to(device), y.to(device)
                logits = model.forward(x)
                end_clamp = min(end, logits.shape[1])
                loss = criterion(logits[:, start:end_clamp], y)
                model.optimizer.zero_grad()
                loss.backward()
                model.zero_frozen_grads()
                model.optimizer.step()

        accs = eval_all_tasks(model, tasks[:task_id + 1], n_classes_per_task, device)
        acc_matrix.append(accs)

    return acc_matrix, model.get_num_params()


# ============================================================================
# Method: BNS-only (controller actions, no Firefly splitting)
# ============================================================================

def run_bns_only(tasks, device, n_classes_per_task, n_epochs):
    """BNS RL controller choosing actions, but 'adapt'/'new' just fine-tune (no split)."""
    from fabs.controller import FABSController, ACTION_NAMES
    from fabs.knowledge_repo import KnowledgeRepo

    model = FABSNet(
        n_classes=n_classes_per_task, device=device,
        dim_hidden=config.DIM_HIDDEN,
    ).to(device)
    controller = FABSController().to(device)
    repo = KnowledgeRepo()
    acc_matrix = []

    K = n_classes_per_task
    criterion = model.criterion

    for task_data in tqdm(tasks, desc='BNS', unit='task'):
        task_id = task_data['task_id']
        if task_id > 0:
            model.grow_output(n_classes_per_task)

        if task_id == 0:
            # Fine-tune only
            for epoch in range(n_epochs):
                model.train()
                for x, y in task_data['train_loader']:
                    x, y = x.to(device), y.to(device)
                    logits = model.forward(x)
                    loss = criterion(logits[:, :K], y)
                    model.optimizer.zero_grad()
                    loss.backward()
                    model.optimizer.step()
        else:
            # Compute state vector
            feat_new = []
            model.eval()
            with torch.no_grad():
                for i, (x, y) in enumerate(task_data['val_loader']):
                    if i >= 5:
                        break
                    x = x.to(device)
                    feat_new.append(model.get_penultimate_features(x))
            new_emb = torch.cat(feat_new).mean(dim=0)
            similarities = repo.compute_similarity(task_id, new_emb.to(device))

            state_vec = torch.zeros(config.MAX_TASKS + 1, device=device)
            for i, s in enumerate(similarities):
                if i < config.MAX_TASKS:
                    state_vec[i] = float(s)

            # Controller iterations (no splitting)
            prev_curr_acc = 0.0
            for iteration in range(config.N_ITERS_PER_TASK):
                actions, log_prob, entropy = controller.forward(
                    state_vec, len(model.layers_to_split)
                )

                # Apply weight transfer actions (reuse/fuse/mask) but skip adapt/new
                for layer_pos, action_idx in enumerate(actions):
                    if layer_pos >= len(model.layers_to_split):
                        break
                    layer_idx = model.layers_to_split[layer_pos]
                    action_name = ACTION_NAMES[action_idx]
                    if action_name in ('reuse', 'mask') and len(similarities) > 0:
                        best_task = int(torch.tensor(similarities).argmax().item())
                        w = repo.get_weights(best_task, layer_idx)
                        if w is not None:
                            model.load_layer_weights(layer_idx, w.to(device), action_name)
                    elif action_name == 'fuse':
                        w = repo.get_fused_weights(layer_idx, list(range(task_id)))
                        if w is not None:
                            model.load_layer_weights(layer_idx, w.to(device), 'fuse')

                # Eval BEFORE training
                acc_before = 0.0
                if task_id > 0:
                    prev_accs = [eval_task(model, tasks[t]['val_loader'], t,
                                          n_classes_per_task, device)
                                 for t in range(task_id)]
                    acc_before = sum(prev_accs) / len(prev_accs)

                # Train
                start = task_id * K
                end = start + K
                params_before = model.get_num_params()
                for epoch in range(config.EPOCHS_PER_ITER):
                    model.train()
                    for x, y in task_data['train_loader']:
                        x, y = x.to(device), y.to(device)
                        logits = model.forward(x)
                        end_clamp = min(end, logits.shape[1])
                        loss = criterion(logits[:, start:end_clamp], y)
                        model.optimizer.zero_grad()
                        loss.backward()
                        model.optimizer.step()

                # Eval AFTER training
                acc_curr = eval_task(model, task_data['val_loader'], task_id,
                                   n_classes_per_task, device)
                acc_after = 0.0
                if task_id > 0:
                    prev_accs = [eval_task(model, tasks[t]['val_loader'], t,
                                          n_classes_per_task, device)
                                 for t in range(task_id)]
                    acc_after = sum(prev_accs) / len(prev_accs)

                reward = controller.compute_reward(
                    acc_before, acc_after, params_before, model.get_num_params(),
                    curr_acc=acc_curr, prev_curr_acc=prev_curr_acc,
                )
                controller.update(log_prob, entropy, reward)
                prev_curr_acc = acc_curr

        repo.save_task(task_id, model, task_data['val_loader'],
                      train_loader=task_data['train_loader'])
        accs = eval_all_tasks(model, tasks[:task_id + 1], n_classes_per_task, device)
        acc_matrix.append(accs)

    return acc_matrix, model.get_num_params()


# ============================================================================
# Method: AdaXpert-only (Wasserstein gate, no splits, no controller)
# ============================================================================

def run_adaxpert_only(tasks, device, n_classes_per_task, n_epochs):
    """AdaXpert gate only — no Firefly splits, no BNS controller.

    In the full paper (Niu et al., ICML 2021), AdaXpert's adaptation condition
    uses accuracy difference H_t = Φ(D_{t-1}) - Φ(D_t) to decide whether to
    run the NAA (Neural Architecture Adjuster). The Wasserstein distance is
    used as *input* to the NAA controller to modulate how much architectural
    change to allow — it's not the gate itself.

    Our FABS implementation simplifies this: DataSensor.needs_adaptation() uses
    WD > epsilon as the gate. Either way, without Firefly splits the "adapt"
    path has no structural changes to make, so both paths just fine-tune. This
    ablation shows that the gate alone (without the mechanisms it gates) cannot
    prevent forgetting.
    """
    from fabs.data_sensor import DataSensor

    model = FABSNet(
        n_classes=n_classes_per_task, device=device,
        dim_hidden=config.DIM_HIDDEN,
    ).to(device)
    sensor = DataSensor(device)
    acc_matrix = []

    K = n_classes_per_task
    criterion = model.criterion

    prev_task_data = None
    for task_data in tqdm(tasks, desc='AdaXpert', unit='task'):
        task_id = task_data['task_id']
        if task_id > 0:
            model.grow_output(n_classes_per_task)
            model.create_optimizer()

        # Gate decision (only meaningful for task > 0)
        if task_id > 0 and prev_task_data is not None:
            needs_adapt = sensor.needs_adaptation(
                model,
                prev_task_data['val_loader'],
                task_data['val_loader'],
                old_task_id=task_id - 1,
                new_task_id=task_id,
                n_classes_per_task=n_classes_per_task,
                epsilon=config.ADAPT_EPSILON,
            )
            # In full FABS, needs_adapt=True triggers Firefly splits + BNS.
            # Here we have neither, so both paths are identical fine-tuning.

        # Fine-tune (same regardless of gate decision)
        start = task_id * K
        end = start + K
        for _ in range(n_epochs):
            model.train()
            for x, y in task_data['train_loader']:
                x, y = x.to(device), y.to(device)
                logits = model.forward(x)
                end_clamp = min(end, logits.shape[1])
                loss = criterion(logits[:, start:end_clamp], y)
                model.optimizer.zero_grad()
                loss.backward()
                model.optimizer.step()

        prev_task_data = task_data
        accs = eval_all_tasks(model, tasks[:task_id + 1], n_classes_per_task, device)
        acc_matrix.append(accs)

    return acc_matrix, model.get_num_params()


# ============================================================================
# Method: FABS (full system)
# ============================================================================

def run_fabs(tasks, device, n_classes_per_task):
    fabs = FABS(device=device, n_tasks=len(tasks),
                n_classes_per_task=n_classes_per_task,
                dim_hidden=config.DIM_HIDDEN,
                log_dir=f'runs/ablation_fabs')
    results = fabs.run(tasks)

    # Build acc_matrix from task_results
    acc_matrix = [tr['task_accs'] for tr in results['task_results']]
    return acc_matrix, fabs.model.get_num_params()


# ============================================================================
# Main
# ============================================================================

ALL_METHODS = ['fixed', 'ewc', 'firefly', 'bns', 'adaxpert', 'fabs']


def main():
    parser = argparse.ArgumentParser(description='FABS ablation study')
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--methods', type=str, default='all',
                        help='Comma-separated methods or "all"')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    n_classes = 10
    n_epochs = config.N_ITERS_PER_TASK * config.EPOCHS_PER_ITER  # 10

    methods = ALL_METHODS if args.methods == 'all' else args.methods.split(',')

    tasks = build_permuted_mnist(n_tasks=args.tasks, data_root='./data/mnist',
                                 n_classes_per_task=n_classes)

    results = {}
    for method in methods:
        print(f'\n{"="*60}')
        print(f'  {method.upper()}')
        print(f'{"="*60}')

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        start = time.time()
        try:
            if method == 'fixed':
                acc_matrix, n_params = run_fixed(tasks, device, n_classes, n_epochs)
            elif method == 'ewc':
                acc_matrix, n_params = run_ewc(tasks, device, n_classes, n_epochs)
            elif method == 'firefly':
                acc_matrix, n_params = run_firefly_only(tasks, device, n_classes, n_epochs)
            elif method == 'bns':
                acc_matrix, n_params = run_bns_only(tasks, device, n_classes, n_epochs)
            elif method == 'adaxpert':
                acc_matrix, n_params = run_adaxpert_only(tasks, device, n_classes, n_epochs)
            elif method == 'fabs':
                acc_matrix, n_params = run_fabs(tasks, device, n_classes)
            else:
                print(f'  Unknown method: {method}')
                continue

            elapsed = time.time() - start
            metrics = compute_metrics(acc_matrix)
            metrics['n_params'] = n_params
            metrics['time'] = elapsed
            metrics['acc_matrix'] = acc_matrix
            results[method] = metrics

            # Print per-task results
            for i, accs in enumerate(acc_matrix):
                accs_str = ', '.join(f'T{j}={a:.3f}' for j, a in enumerate(accs))
                print(f'  After T{i}: {accs_str}')
            print(f'  Avg Acc: {metrics["avg_accuracy"]:.4f}')
            print(f'  BWT: {metrics["backward_transfer"]:.4f}')
            print(f'  Forgetting: {metrics["forgetting"]:.4f}')
            print(f'  Params: {n_params:,}')
            print(f'  Time: {elapsed:.1f}s')

        except Exception as e:
            print(f'  ERROR: {e}')
            import traceback
            traceback.print_exc()
            results[method] = {'error': str(e)}

    # Summary table
    print(f'\n{"="*60}')
    print('SUMMARY')
    print(f'{"="*60}')
    print(f'{"Method":<10} {"Avg Acc":>8} {"BWT":>8} {"Forget":>8} {"Params":>10} {"Time":>8}')
    print('-' * 56)
    for method in methods:
        r = results.get(method, {})
        if 'error' in r:
            print(f'{method:<10} {"ERROR":>8}')
        elif r:
            print(f'{method:<10} '
                  f'{r["avg_accuracy"]*100:>7.1f}% '
                  f'{r["backward_transfer"]*100:>7.1f}% '
                  f'{r["forgetting"]*100:>7.1f}% '
                  f'{r["n_params"]:>10,} '
                  f'{r["time"]:>7.1f}s')

    # Save results
    os.makedirs('results', exist_ok=True)
    save_results = {}
    for method, r in results.items():
        if 'error' not in r:
            save_results[method] = {
                'avg_accuracy': r['avg_accuracy'],
                'backward_transfer': r['backward_transfer'],
                'forgetting': r['forgetting'],
                'final_accs': r['final_accs'],
                'acc_matrix': r['acc_matrix'],
                'n_params': r['n_params'],
                'time': r['time'],
            }
    with open('results/ablation_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f'\nResults saved to results/ablation_results.json')


if __name__ == '__main__':
    main()
