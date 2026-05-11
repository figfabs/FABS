"""
Width-NAS ablation (option B: lock-at-task-0).

Configs:
  A_rl_baseline    — current FABS (RL controller, Firefly growth)
  B_widthnas_snip  — width search at task 0 with snip, freeze arch
  C_widthnas_plain — width search at task 0 with plain, freeze arch
  D_widthnas_params— width search at task 0 with #params, freeze arch (cheap baseline)

Decision rule:
  - If any width-NAS config matches RL within 1pt TI and 2pt CI: width matters,
    consider Phase 3 (option C, monotone-grow).
  - Else: abandon width-NAS for this codebase, return to logit-distillation.

3-task pMNIST, single seed=42. Subprocess-isolated to defeat default-arg trap.
Single training (memory rule). iGPU.
"""
import sys, os, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import torch


CONFIGS = {
    'A_rl_baseline':     dict(CONTROLLER_TYPE='rl'),
    'B_widthnas_snip':   dict(CONTROLLER_TYPE='width_nas', WIDTH_NAS_PROXY='snip'),
    'C_widthnas_plain':  dict(CONTROLLER_TYPE='width_nas', WIDTH_NAS_PROXY='plain'),
    'D_widthnas_params': dict(CONTROLLER_TYPE='width_nas', WIDTH_NAS_PROXY='params'),
}


def temp() -> str:
    try:
        out = subprocess.run(['sensors'], capture_output=True, text=True, timeout=2).stdout
        for line in out.splitlines():
            if 'Tctl' in line:
                return line.split(':')[1].strip().split()[0]
    except Exception:
        pass
    return '?'


def run_one(name, cfg, tasks_n, device, seed):
    overrides = ' ; '.join([f'config.{k} = {repr(v)}' for k, v in cfg.items()])
    cmd = [
        'python', '-u', '-c',
        f"""
import sys, json, time, random
sys.path.insert(0, '.')
import numpy as np
import torch
import config
config.N_CLASSES_PER_TASK = 10
config.N_ITERS_PER_TASK = 1
config.EPOCHS_PER_ITER = 1
config.DIM_HIDDEN = 16
config.WIDTH_NAS_N_CANDIDATES = 64
config.WIDTH_NAS_TOP_K = 1
config.WIDTH_NAS_VERBOSE = True
{overrides}

torch.manual_seed({seed})
np.random.seed({seed})
random.seed({seed})

from data.mnist_tasks import build_permuted_mnist
from fabs import FABS

tasks = build_permuted_mnist(n_tasks={tasks_n}, data_root='./data/mnist', n_classes_per_task=10)
device = torch.device('{device.type}')
if device.type == 'cuda':
    torch.cuda.reset_peak_memory_stats(device)

fabs_inst = FABS(device=device, n_tasks={tasks_n}, n_classes_per_task=10,
                 dim_hidden=config.DIM_HIDDEN, log_dir='runs/widthnas/{name}')
t0 = time.time()
out = fabs_inst.run(tasks)
dt = time.time() - t0
ti, ci = fabs_inst._evaluate_all_dual(tasks)
peak = (torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == 'cuda' else 0.0

chosen_widths = getattr(fabs_inst, 'width_nas_widths', None)

result = dict(
    name='{name}',
    aia=float(out['final_avg_acc']),
    task_il_faa=float(sum(ti)/len(ti)),
    class_il_faa=float(sum(ci)/len(ci)),
    task_il_accs=[float(a) for a in ti],
    class_il_accs=[float(a) for a in ci],
    wall_seconds=float(dt),
    n_params=int(fabs_inst.model.get_num_params()),
    peak_mb=float(peak),
    chosen_widths=chosen_widths,
)
print('__RESULT__', json.dumps(result))
"""
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
    out = proc.stdout
    for line in out.splitlines():
        if line.startswith('__RESULT__'):
            r = json.loads(line[len('__RESULT__'):].strip())
            r['config'] = cfg
            r['temp_after'] = temp()
            return r
    raise RuntimeError(f'no result line. stderr tail: {proc.stderr[-1500:]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--out', type=str, default='results/width_nas_3task.json')
    parser.add_argument('--configs', nargs='+', default=list(CONFIGS.keys()))
    args = parser.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'[device] {device} | Tctl={temp()}', flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = []
    for name in args.configs:
        if name not in CONFIGS:
            print(f'  !! unknown config: {name}', flush=True)
            continue
        cfg = CONFIGS[name]
        print(f'\n{"="*60}\n{name}: {cfg} | Tctl={temp()}\n{"="*60}', flush=True)
        try:
            r = run_one(name, cfg, args.tasks, device, args.seed)
            results.append(r)
            print(f'  -> TI-FAA={r["task_il_faa"]:.4f} CI-FAA={r["class_il_faa"]:.4f} '
                  f'{r["wall_seconds"]:.1f}s params={r["n_params"]:,} '
                  f'widths={r.get("chosen_widths")} peak={r["peak_mb"]:.1f}MB '
                  f'Tctl={r["temp_after"]}', flush=True)
        except Exception as e:
            import traceback
            print(f'  !! FAILED: {e}', flush=True)
            traceback.print_exc()
            results.append({'name': name, 'config': cfg, 'error': str(e)})

        with open(args.out, 'w') as f:
            json.dump({'tasks': args.tasks, 'seed': args.seed, 'results': results}, f, indent=2)

    print(f'\n{"="*60}\nSummary\n{"="*60}', flush=True)
    print(f'{"name":<22} {"TI-FAA":>8} {"CI-FAA":>8} {"sec":>7} {"params":>10} {"widths":>20}')
    for r in results:
        if 'error' in r:
            print(f'{r["name"]:<22} ERROR')
        else:
            print(f'{r["name"]:<22} {r["task_il_faa"]:8.4f} {r["class_il_faa"]:8.4f} '
                  f'{r["wall_seconds"]:7.1f} {r["n_params"]:>10,} '
                  f'{str(r.get("chosen_widths") or "-"):>20}')


if __name__ == '__main__':
    main()
