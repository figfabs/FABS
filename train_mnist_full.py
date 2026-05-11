"""
FABS Permuted-MNIST / N-task with FULL metric capture (TI-priority).

Mirrors train_cifar10_full.py. pMNIST is domain-IL: all tasks share the 10
classes, but each task applies a different fixed pixel permutation. Task-IL
slice == Class-IL slice (single 10-way head), so dual eval reports the same
number; we keep the field for parity with the CIFAR script.

Usage:
    python train_mnist_full.py --device cuda --tasks 3 \\
        --iters_per_task 1 --epochs_per_iter 1 \\
        --derpp_alpha 0.5 --derpp_beta 0.5 \\
        --tag pmnist_smoke_derpp \\
        --output results/pmnist_smoke_derpp.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, time, random
from collections import Counter
import numpy as np
import torch
import config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--tasks', type=int, default=3)
    p.add_argument('--classes_per_task', type=int, default=10)
    p.add_argument('--iters_per_task', type=int, default=config.N_ITERS_PER_TASK)
    p.add_argument('--epochs_per_iter', type=int, default=config.EPOCHS_PER_ITER)
    p.add_argument('--dim_hidden', type=int, default=config.DIM_HIDDEN)
    p.add_argument('--max_params', type=int, default=config.MAX_PARAMS)
    p.add_argument('--replay_size', type=int, default=config.REPLAY_SIZE)
    p.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--seed', type=int, default=config.DATA_SEED)
    p.add_argument('--data_root', type=str, default='./data/mnist')
    p.add_argument('--output', type=str, default='results/fabs_pmnist_full.json')
    p.add_argument('--tag', type=str, default='baseline')
    p.add_argument('--controller_type', type=str, default='rl',
                   choices=['rl', 'width_nas'])
    p.add_argument('--width_nas_n_candidates', type=int, default=64)
    p.add_argument('--width_nas_proxy', type=str, default='snip')
    p.add_argument('--derpp_alpha', type=float, default=0.0)
    p.add_argument('--derpp_beta', type=float, default=1.0)
    p.add_argument('--backbone', type=str, default='small_cnn',
                   choices=['small_cnn', 'mlp', 'resnet18'])
    return p.parse_args()


def compute_metrics(task_results, dual_til, dual_cil):
    T = len(task_results)
    R_final = task_results[-1]['task_accs']
    R_diag = [task_results[i]['task_accs'][i] for i in range(T)]

    faa = float(np.mean(R_final))
    aia = float(np.mean([tr['avg_acc'] for tr in task_results]))

    if T > 1:
        bwt = float(np.mean([R_final[i] - R_diag[i] for i in range(T - 1)]))
    else:
        bwt = 0.0

    forgets = []
    for i in range(T - 1):
        col = []
        for t in range(i, T):
            row = task_results[t]['task_accs']
            if i < len(row):
                col.append(row[i])
        if col:
            forgets.append(max(col) - R_final[i])
    f_metric = float(np.mean(forgets)) if forgets else 0.0

    R_matrix = []
    for t in range(T):
        row = task_results[t]['task_accs']
        R_matrix.append([float(x) for x in row] + [None] * (T - len(row)))

    out = {
        'faa_til': faa,
        'aia_til': aia,
        'bwt_til': bwt,
        'forgetting_til': f_metric,
        'R_diag_til': R_diag,
        'R_final_til': R_final,
        'R_matrix_til': R_matrix,
    }

    if dual_til is not None and dual_cil is not None:
        out['faa_til_dual'] = float(np.mean(dual_til))
        out['faa_cil_dual'] = float(np.mean(dual_cil))
        out['per_task_til_dual'] = [float(x) for x in dual_til]
        out['per_task_cil_dual'] = [float(x) for x in dual_cil]

    return out


def main():
    args = parse_args()

    # Override BEFORE FABS import (default-arg capture trap)
    config.N_ITERS_PER_TASK = args.iters_per_task
    config.EPOCHS_PER_ITER = args.epochs_per_iter
    config.N_TASKS = args.tasks
    config.N_CLASSES_PER_TASK = args.classes_per_task
    config.MAX_TASKS = max(config.MAX_TASKS, args.tasks)
    config.DIM_HIDDEN = args.dim_hidden
    config.MAX_PARAMS = args.max_params
    config.REPLAY_SIZE = args.replay_size
    config.BATCH_SIZE = args.batch_size
    config.CONTROLLER_TYPE = args.controller_type
    config.WIDTH_NAS_N_CANDIDATES = args.width_nas_n_candidates
    config.WIDTH_NAS_PROXY = args.width_nas_proxy
    config.DERPP_ALPHA = args.derpp_alpha
    config.DERPP_BETA = args.derpp_beta

    from data.mnist_tasks import build_permuted_mnist
    from fabs import FABS

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Run: {args.tag}")
    print(f"Device: {device}")
    print(f"Permuted-MNIST: {args.tasks} tasks (domain-IL, 10 classes shared)")
    print(f"Hyperparams: dim_hidden={args.dim_hidden}, iters={args.iters_per_task}, "
          f"epochs/iter={args.epochs_per_iter}, max_params={args.max_params}, "
          f"replay={args.replay_size}, derpp_alpha={args.derpp_alpha}, "
          f"derpp_beta={args.derpp_beta}, controller={args.controller_type}")

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tasks = build_permuted_mnist(
        n_tasks=args.tasks,
        seed=args.seed,
        data_root=args.data_root,
        n_classes_per_task=args.classes_per_task,
    )

    fabs = FABS(device=device, n_tasks=args.tasks,
                n_classes_per_task=args.classes_per_task,
                dim_hidden=args.dim_hidden,
                log_dir=f'runs/fabs_pmnist_{args.tag}',
                backbone=args.backbone)

    diag_path = args.output.replace('.json', '_controller_diag.jsonl')
    os.makedirs(os.path.dirname(diag_path), exist_ok=True)
    fabs.controller.diag_log_path = diag_path
    open(diag_path, 'w').close()

    init_params = fabs.model.get_num_params() if fabs.model is not None else 0
    if fabs.model is None:
        print("Initial params: deferred (Width-NAS picks at task 0)")
    else:
        print(f"Initial params: {init_params:,}")

    start = time.time()
    results = fabs.run(tasks)
    train_time = time.time() - start

    dual_til, dual_cil = None, None
    try:
        til, cil = fabs._evaluate_all_dual(tasks)
        dual_til = list(til); dual_cil = list(cil)
    except Exception as e:
        print(f"[warn] dual_eval failed: {e}")

    metrics = compute_metrics(results['task_results'], dual_til, dual_cil)

    peak_gpu_mb = 0.0
    if device.type == 'cuda':
        try:
            peak_gpu_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        except Exception:
            peak_gpu_mb = 0.0

    final_params = fabs.model.get_num_params()
    param_per_task = [tr['n_params'] for tr in results['task_results']]
    growth_ratio = final_params / max(init_params, 1)
    time_per_task = [tr.get('train_time', 0.0) for tr in results['task_results']]
    w_dists = [tr.get('w_dist', 0.0) for tr in results['task_results']]

    repl_n = 0
    try:
        for _tid, buf in fabs.repo.replay_buffers.items():
            if isinstance(buf, dict) and 'X' in buf:
                repl_n += int(buf['X'].shape[0])
            elif hasattr(buf, '__len__'):
                repl_n += len(buf)
    except Exception:
        pass

    bn_snap_n = 0
    try:
        bn_snap_n = len(fabs.repo.bn_stats)
    except Exception:
        pass

    action_counts = Counter()
    n_actions_logged = 0
    try:
        action_names = ['reuse', 'fuse', 'mask', 'adapt', 'new']
        with open(diag_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    for a in rec.get('actions', []):
                        if 0 <= a < len(action_names):
                            action_counts[action_names[a]] += 1
                            n_actions_logged += 1
                except Exception:
                    continue
    except Exception:
        pass
    action_dist = {k: action_counts.get(k, 0) / max(n_actions_logged, 1)
                   for k in ['reuse', 'fuse', 'mask', 'adapt', 'new']}

    sd_bytes = sum(p.numel() * p.element_size() for p in fabs.model.parameters())

    print("\n=== Per-task summary ===")
    print(f"{'Task':>4} | {'R[i,i]':>7} | {'mean':>7} | {'params':>8} | {'time(s)':>7}")
    for i, tr in enumerate(results['task_results']):
        diag_acc = tr['task_accs'][i] if i < len(tr['task_accs']) else float('nan')
        print(f"{i+1:>4} | {diag_acc:.4f} | {tr['avg_acc']:.4f} | "
              f"{tr['n_params']:>8} | {tr.get('train_time', 0):>7.1f}")

    print("\n=== R matrix (Task-IL) ===")
    for t, row in enumerate(metrics['R_matrix_til']):
        cells = []
        for v in row:
            cells.append(f"{v:.3f}" if v is not None else "  -  ")
        print(f"  t={t}: {' '.join(cells)}")

    print("\n=== Headline metrics (Task-IL) ===")
    print(f"FAA           = {metrics['faa_til']:.4f}")
    print(f"AIA           = {metrics['aia_til']:.4f}")
    print(f"BWT           = {metrics['bwt_til']:+.4f}")
    print(f"Forgetting F  = {metrics['forgetting_til']:.4f}")
    if 'faa_til_dual' in metrics:
        print(f"Dual Task-IL  = {metrics['faa_til_dual']:.4f}")
        print(f"Dual Class-IL = {metrics['faa_cil_dual']:.4f}")

    print("\n=== Efficiency ===")
    print(f"Wallclock total: {train_time:.1f}s ({train_time/60:.1f}min)")
    print(f"Time per task : {[f'{t:.1f}' for t in time_per_task]}")
    print(f"Peak GPU mem  : {peak_gpu_mb:.1f} MB")

    print("\n=== Capacity ===")
    print(f"Initial params: {init_params:,}")
    print(f"Final params  : {final_params:,}")
    print(f"Growth ratio  : {growth_ratio:.3f}")
    print(f"State-dict size: {sd_bytes/1024:.1f} KB")
    print(f"Param trajectory: {param_per_task}")

    print("\n=== Controller / sensor ===")
    print(f"Action distribution: {action_dist}")
    print(f"Actions logged    : {n_actions_logged}")
    print(f"W2 per task       : {[f'{w:.4f}' for w in w_dists]}")
    print(f"Adapt triggers    : {sum(1 for w in w_dists if w > 0)}/{len(w_dists)}")

    print("\n=== Replay state ===")
    print(f"Replay buffer total: {repl_n} samples")
    print(f"BN snapshots       : {bn_snap_n}")

    out = {
        'tag': args.tag,
        'args': vars(args),
        'benchmark': 'permuted_mnist',
        'metrics': metrics,
        'efficiency': {
            'wallclock_s': train_time,
            'wallclock_min': train_time / 60,
            'time_per_task_s': time_per_task,
            'peak_gpu_mem_mb': peak_gpu_mb,
        },
        'capacity': {
            'init_params': init_params,
            'final_params': final_params,
            'growth_ratio': growth_ratio,
            'state_dict_bytes': sd_bytes,
            'param_per_task': param_per_task,
        },
        'controller': {
            'action_distribution': action_dist,
            'n_actions_logged': n_actions_logged,
            'diag_log_path': diag_path,
        },
        'sensor': {
            'w_dist_per_task': w_dists,
            'adapt_triggers': sum(1 for w in w_dists if w > 0),
        },
        'replay': {
            'total_samples': repl_n,
            'bn_snapshots': bn_snap_n,
        },
        'task_results': results['task_results'],
        'final_avg_acc_til': results['final_avg_acc'],
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {args.output}")
    print(f"Controller diag at {diag_path}")

    ckpt_path = args.output.replace('.json', '_checkpoint.pt')
    save_dict = {
        'tag': args.tag,
        'args': vars(args),
        'benchmark': 'permuted_mnist',
        'model_state_dict': fabs.model.state_dict(),
        'controller_state_dict': fabs.controller.state_dict(),
        'final_params': final_params,
        'init_params': init_params,
        'final_avg_acc_til': results['final_avg_acc'],
        'metrics': metrics,
    }
    try:
        save_dict['repo_replay_buffers'] = {
            tid: ({k: v.cpu() if hasattr(v, 'cpu') else v for k, v in buf.items()}
                  if isinstance(buf, dict) else buf)
            for tid, buf in fabs.repo.replay_buffers.items()
        }
    except Exception as e:
        print(f"[warn] repo replay save failed: {e}")
    try:
        save_dict['repo_bn_stats'] = {
            tid: [{sk: sv.cpu() if hasattr(sv, 'cpu') else sv
                   for sk, sv in stats.items()}
                  for stats in stats_list]
            for tid, stats_list in fabs.repo.bn_stats.items()
        }
    except Exception as e:
        print(f"[warn] repo bn save failed: {e}")
    try:
        save_dict['repo_task_embeddings'] = {
            tid: emb.cpu() if hasattr(emb, 'cpu') else emb
            for tid, emb in getattr(fabs.repo, 'task_embeddings', {}).items()
        }
    except Exception:
        pass

    torch.save(save_dict, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path} ({os.path.getsize(ckpt_path)/1024/1024:.1f} MB)")


if __name__ == '__main__':
    main()
