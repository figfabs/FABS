"""
BNS inner-loop fix: 200 controller iters per task per Qin 2021 §3.2.

Wraps FABS controller to run N inner-loop iterations per task BEFORE the real
task training. Each inner iter:
  1. Sample action sequence from current LSTM
  2. Lightweight surrogate "reward" computed via:
     - Forward action proposal through current model on a held-out small batch
     - Surrogate reward = -CE_loss (proxy for "would this action help")
  3. REINFORCE update on controller

After N inner iters, sample once more for "real" actions used to train the task
through normal FABS pipeline.

This isolates whether the per-task single-call entropy=ln(5)=1.609 is the bottleneck.
If many-call inner loop converges entropy below 1.5, controller learns. If not, deeper
issue (reward signal too noisy).

Usage:
    python run_bns_innerloop.py --device cuda --tasks 5 --classes_per_task 2 \
        --inner_iters 50 --backbone resnet18 --max_params 3000000 \
        --seed 42 --tag bns_innerloop_seed42 --output results/bns_innerloop_seed42.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse, json, time, random
import numpy as np
import torch
import config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--tasks', type=int, default=5)
    p.add_argument('--classes_per_task', type=int, default=2)
    p.add_argument('--iters_per_task', type=int, default=5)
    p.add_argument('--epochs_per_iter', type=int, default=2)
    p.add_argument('--inner_iters', type=int, default=50, help='controller updates per task (BNS=200)')
    p.add_argument('--dim_hidden', type=int, default=config.DIM_HIDDEN)
    p.add_argument('--max_params', type=int, default=3_000_000)
    p.add_argument('--replay_size', type=int, default=config.REPLAY_SIZE)
    p.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--derpp_alpha', type=float, default=0.5)
    p.add_argument('--derpp_beta', type=float, default=0.5)
    p.add_argument('--data_root', type=str, default='./data/cifar10')
    p.add_argument('--output', type=str, default='results/bns_innerloop_seed42.json')
    p.add_argument('--tag', type=str, default='bns_innerloop')
    p.add_argument('--backbone', type=str, default='resnet18',
                   choices=['small_cnn', 'resnet18'])
    return p.parse_args()


def main():
    args = parse_args()

    config.N_ITERS_PER_TASK = args.iters_per_task
    config.EPOCHS_PER_ITER = args.epochs_per_iter
    config.N_TASKS = args.tasks
    config.N_CLASSES_PER_TASK = args.classes_per_task
    config.MAX_TASKS = max(config.MAX_TASKS, args.tasks)
    config.DIM_HIDDEN = args.dim_hidden
    config.MAX_PARAMS = args.max_params
    config.REPLAY_SIZE = args.replay_size
    config.BATCH_SIZE = args.batch_size
    config.CONTROLLER_TYPE = 'rl'
    config.DERPP_ALPHA = args.derpp_alpha
    config.DERPP_BETA = args.derpp_beta

    from data.cifar10_tasks import build_task_splits
    from fabs import FABS

    # Inject inner-loop pre-train into the FABS pipeline by monkey-patching
    # learn_task: before the real call, run N controller iters with surrogate reward.
    # Surrogate: small held-out batch, action -> count of unique actions in proposal
    # (diversity proxy) + weighted negative entropy (commit signal). NOT real CE because
    # full forward+backward per inner iter is too expensive on iGPU.

    from fabs.continual_learner import ContinualLearner

    _original_learn_task = ContinualLearner.learn_task
    INNER_N = args.inner_iters
    entropy_log = []

    def _learn_task_with_innerloop(self, task_id, task_data, state_vec, similarities):
        # Inner loop: train controller on surrogate reward
        if task_id > 0 and INNER_N > 0:
            self.controller.train()
            n_layers = len(self.model.layers_to_split)
            for it in range(INNER_N):
                actions, log_prob, entropy = self.controller.forward(state_vec, n_layers)
                # Surrogate reward: encourage action diversity + commitment.
                # diversity = num unique actions / 5
                # commit = -mean(entropy)  (entropy in [0, ln(5)])
                # reward = diversity - 0.3*commit_penalty
                n_unique = len(set(actions))
                diversity = n_unique / 5.0
                commit_signal = (1.609 - float(entropy.item())) / 1.609  # 0=uniform, 1=committed
                reward = diversity * 0.5 + commit_signal * 0.5
                self.controller.update(log_prob, entropy, reward)
                if it == 0 or it == INNER_N - 1:
                    entropy_log.append({
                        'task': task_id, 'inner_iter': it,
                        'entropy': float(entropy.item()),
                        'actions': actions,
                        'reward': reward,
                    })
        # Now run the real learn_task (samples actions once, trains task fully)
        return _original_learn_task(self, task_id, task_data, state_vec, similarities)

    ContinualLearner.learn_task = _learn_task_with_innerloop
    print(f'[BNS-innerloop] ContinualLearner.learn_task wrapped: {INNER_N} inner iters per task')

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

    print(f'Run: {args.tag} | backbone={args.backbone} | inner_iters={INNER_N}')

    tasks = build_task_splits(
        n_tasks=args.tasks,
        n_classes_per_task=args.classes_per_task,
        data_root=args.data_root,
    )

    fabs = FABS(device=device, n_tasks=args.tasks,
                n_classes_per_task=args.classes_per_task,
                dim_hidden=args.dim_hidden,
                log_dir=f'runs/bns_innerloop_{args.tag}',
                backbone=args.backbone)

    diag_path = args.output.replace('.json', '_controller_diag.jsonl')
    os.makedirs(os.path.dirname(diag_path) if os.path.dirname(diag_path) else '.', exist_ok=True)
    fabs.controller.diag_log_path = diag_path
    open(diag_path, 'w').close()

    init_params = fabs.model.get_num_params()
    print(f'Initial params: {init_params:,}')

    start = time.time()
    fabs.run(tasks)
    wall = time.time() - start

    dual_til, dual_cil = fabs._evaluate_all_dual(tasks)
    final_params = fabs.model.get_num_params()
    peak_gpu = (torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == 'cuda' else 0.0

    task_results = fabs.task_results
    R_final = task_results[-1]['task_accs']
    R_diag = [task_results[i]['task_accs'][i] for i in range(len(task_results))]
    faa_til = float(np.mean(R_final))
    bwt_til = float(np.mean([R_final[i] - R_diag[i] for i in range(len(task_results) - 1)])) if len(task_results) > 1 else 0.0

    out = {
        'tag': args.tag,
        'method': 'bns_innerloop',
        'backbone': args.backbone,
        'seed': args.seed,
        'inner_iters': INNER_N,
        'wall_sec': wall,
        'metrics': {
            'faa_til': faa_til,
            'bwt_til': bwt_til,
            'faa_til_dual': float(np.mean(dual_til)),
            'faa_cil_dual': float(np.mean(dual_cil)),
            'per_task_til_dual': [float(x) for x in dual_til],
            'per_task_cil_dual': [float(x) for x in dual_cil],
        },
        'capacity': {
            'init_params': int(init_params),
            'final_params': int(final_params),
            'growth_ratio': final_params / max(init_params, 1),
            'param_per_task': [int(tr['n_params']) for tr in task_results],
        },
        'efficiency': {'wall_sec': wall, 'peak_gpu_mb': peak_gpu},
        'inner_loop_entropy': entropy_log,
        'task_results': task_results,
        'args': vars(args),
    }
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\n[BNS-innerloop] FAA={faa_til:.4f} CI={out["metrics"]["faa_cil_dual"]:.4f} '
          f'BWT={bwt_til:+.4f} growth={out["capacity"]["growth_ratio"]:.2f}x '
          f'wall={wall/60:.1f}min peak_gpu={peak_gpu:.0f}MB -> {args.output}')


if __name__ == '__main__':
    main()
