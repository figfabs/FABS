"""
BNS-standalone — FABS minus Firefly minus DER++.
Disables actions {adapt, new} via logit mask on FABSController.forward,
sets DERPP_ALPHA=DERPP_BETA=0. Keeps RL LSTM controller + replay + per-task BN.

Usage:
    python run_bns_standalone.py --device cuda --tasks 5 --classes_per_task 2 \
        --iters_per_task 5 --epochs_per_iter 2 --backbone resnet18 \
        --max_params 3000000 --seed 42 \
        --tag bns_standalone_seed42 \
        --output results/bns_standalone_seed42.json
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
    p.add_argument('--dim_hidden', type=int, default=config.DIM_HIDDEN)
    p.add_argument('--max_params', type=int, default=3_000_000)
    p.add_argument('--replay_size', type=int, default=config.REPLAY_SIZE)
    p.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data_root', type=str, default='./data/cifar10')
    p.add_argument('--output', type=str, default='results/bns_standalone_seed42.json')
    p.add_argument('--tag', type=str, default='bns_standalone')
    p.add_argument('--backbone', type=str, default='resnet18',
                   choices=['small_cnn', 'resnet18'])
    return p.parse_args()


def main():
    args = parse_args()

    # Override BEFORE FABS import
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
    config.DERPP_ALPHA = 0.0
    config.DERPP_BETA = 0.0  # disable DER++ entirely

    from data.cifar10_tasks import build_task_splits
    from fabs import FABS
    from fabs.controller import FABSController

    # Monkey-patch controller.forward to mask {adapt, new} = indices 3, 4
    _original_forward = FABSController.forward
    NEG_INF = -1e9

    def _bns_forward(self, state_vec, n_layers):
        device = state_vec.device
        hx = torch.zeros(1, self.lstm_hidden, device=device)
        cx = torch.zeros(1, self.lstm_hidden, device=device)
        prev_action = torch.zeros(1, dtype=torch.long, device=device)
        actions = []
        log_probs = []
        entropies = []
        logits_per_layer = []
        s = state_vec.unsqueeze(0)
        for _ in range(n_layers):
            a_emb = self.action_embed(prev_action)
            inp = torch.cat([s, a_emb], dim=1)
            hx, cx = self.lstm_cell(inp, (hx, cx))
            logits = self.action_head(hx)  # [1, 5]
            # Mask growth actions (adapt=3, new=4)
            mask = torch.zeros_like(logits)
            mask[0, 3] = NEG_INF
            mask[0, 4] = NEG_INF
            logits = logits + mask
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            actions.append(int(action.item()))
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            logits_per_layer.append(logits.detach().flatten().cpu().tolist())
            prev_action = action
        log_prob = torch.stack(log_probs).sum()
        entropy = torch.stack(entropies).mean()
        return actions, log_prob, entropy

    FABSController.forward = _bns_forward
    print(f'[BNS-standalone] FABSController.forward patched: {{adapt,new}} masked')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f'Run: {args.tag}')
    print(f'Device: {device}, backbone: {args.backbone}')
    print(f'Tasks: {args.tasks}x{args.classes_per_task}, iters={args.iters_per_task}, epochs/iter={args.epochs_per_iter}')

    tasks = build_task_splits(
        n_tasks=args.tasks,
        n_classes_per_task=args.classes_per_task,
        data_root=args.data_root,
    )

    fabs = FABS(device=device, n_tasks=args.tasks,
                n_classes_per_task=args.classes_per_task,
                dim_hidden=args.dim_hidden,
                log_dir=f'runs/bns_standalone_{args.tag}',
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

    # Dual eval at end
    dual_til, dual_cil = fabs._evaluate_all_dual(tasks)
    final_params = fabs.model.get_num_params()
    peak_gpu = (torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == 'cuda' else 0.0

    # Build result
    task_results = fabs.task_results
    R_final = task_results[-1]['task_accs']
    R_diag = [task_results[i]['task_accs'][i] for i in range(len(task_results))]
    faa_til = float(np.mean(R_final))
    bwt_til = float(np.mean([R_final[i] - R_diag[i] for i in range(len(task_results) - 1)])) if len(task_results) > 1 else 0.0

    out = {
        'tag': args.tag,
        'method': 'bns_standalone',
        'backbone': args.backbone,
        'seed': args.seed,
        'n_tasks': args.tasks,
        'classes_per_task': args.classes_per_task,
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
        'efficiency': {
            'wall_sec': wall,
            'peak_gpu_mb': peak_gpu,
        },
        'task_results': task_results,
        'args': vars(args),
    }

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\n[BNS-standalone] FAA_TI={faa_til:.4f} CI={out["metrics"]["faa_cil_dual"]:.4f} '
          f'BWT={bwt_til:+.4f} growth={out["capacity"]["growth_ratio"]:.2f}x '
          f'wall={wall/60:.1f}min peak_gpu={peak_gpu:.0f}MB -> {args.output}')


if __name__ == '__main__':
    main()
