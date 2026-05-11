"""Exp 3 — Sensor effectiveness probe via W2 vs ΔFAA correlation.

No training. Pure JSON analysis on existing results.

Question: does the DataSensor W2 distance per task carry signal about how much
the model learned on that task (via growth-driven gain)?

For each FABS run on disk:
  - W2_t = sensor.w_dist_per_task[t]            (distance task t vs prior)
  - ΔFAA_t = R_diag_til[t] - R_diag_til[t-1]    (per-task accuracy gain)
  - Or absolute task-t accuracy R_diag_til[t]

Spearman ρ(W2_t, R_diag_til[t]) per run + pooled across seeds.

If W2 carries signal: high ρ (positive or negative — direction TBD).
If W2 is noise: ρ near zero.

Output: results/sensor_w2_signal.json + stdout one-liner.
"""
import json
import os
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))

RUNS = [
    ('fabs_resnet18_seed42', 'results/fabs_resnet18_seed42.json'),
    ('fabs_resnet18_seed42_alpha0', 'results/fabs_resnet18_seed42_alpha0.json'),
    ('fabs_resnet18_seed43', 'results/fabs_resnet18_seed43.json'),
    ('fabs_resnet18_seed44', 'results/fabs_resnet18_seed44.json'),
    ('fabs_cifar10_derpp_smallcnn_seed42', 'results/fabs_cifar10_derpp.json'),
    ('fabs_cifar10_derpp_smallcnn_seed43', 'results/fabs_cifar10_derpp_seed43.json'),
    ('pmnist_mlp_seed42', 'results/pmnist_fabs_mlp_rl_10task_seed42.json'),
]


def analyze(name, path):
    full = os.path.join(BASE, path)
    if not os.path.exists(full):
        return None
    d = json.load(open(full))
    sensor = d.get('sensor', {})
    w2 = sensor.get('w_dist_per_task', [])
    metrics = d.get('metrics', {})
    r_diag = metrics.get('R_diag_til', [])

    if len(w2) != len(r_diag) or len(w2) < 3:
        return {'name': name, 'note': 'insufficient or mismatched data', 'n_tasks': len(w2)}

    w2_post = w2[1:]
    r_post = r_diag[1:]
    delta_post = [r_post[i] - r_post[i - 1] if i > 0 else 0.0 for i in range(len(r_post))]

    out = {'name': name, 'n_tasks': len(w2)}

    if len(set(w2_post)) > 1 and len(set(r_post)) > 1:
        rho_acc, p_acc = stats.spearmanr(w2_post, r_post)
        out['rho_w2_vs_acc'] = float(rho_acc)
        out['p_w2_vs_acc'] = float(p_acc)
    else:
        out['rho_w2_vs_acc'] = None

    if len(set(w2_post[1:])) > 1 and len(set(delta_post[1:])) > 1:
        rho_d, p_d = stats.spearmanr(w2_post[1:], delta_post[1:])
        out['rho_w2_vs_delta'] = float(rho_d)
        out['p_w2_vs_delta'] = float(p_d)
    else:
        out['rho_w2_vs_delta'] = None

    out['w2_post'] = [round(x, 4) for x in w2_post]
    out['r_diag_post'] = [round(x, 4) for x in r_post]
    return out


def pool_resnet(results):
    pooled_w2 = []
    pooled_r = []
    for r in results:
        if r is None or 'resnet' not in r['name']:
            continue
        if 'w2_post' in r and 'r_diag_post' in r:
            pooled_w2.extend(r['w2_post'])
            pooled_r.extend(r['r_diag_post'])
    if len(pooled_w2) < 4 or len(set(pooled_w2)) < 2 or len(set(pooled_r)) < 2:
        return None
    rho, p = stats.spearmanr(pooled_w2, pooled_r)
    return {'n': len(pooled_w2), 'rho': float(rho), 'p': float(p),
            'note': 'pooled across all FABS-ResNet seeds (post-task-0 entries)'}


def main():
    out_path = os.path.join(BASE, 'results/sensor_w2_signal.json')

    per_run = []
    for name, path in RUNS:
        r = analyze(name, path)
        if r is not None:
            per_run.append(r)

    pooled = pool_resnet(per_run)

    out = {
        'description': 'Spearman correlation between sensor W2 distance and per-task accuracy on existing FABS runs. Probes whether W2 carries signal about task learning value.',
        'per_run': per_run,
        'pooled_resnet': pooled,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    print('=== Exp 3 — W2 vs accuracy correlation ===')
    for r in per_run:
        rho_acc = r.get('rho_w2_vs_acc')
        if rho_acc is not None:
            print(f"  {r['name']:40s} ρ(W2, R_diag)={rho_acc:+.3f} (n={r['n_tasks']-1})")
        else:
            print(f"  {r['name']:40s} insufficient variance")
    if pooled is not None:
        print(f"\n  POOLED FABS-ResNet: ρ={pooled['rho']:+.3f}, n={pooled['n']}, p={pooled['p']:.4f}")
    print(f'\n[Exp 3] saved → {out_path}')


if __name__ == '__main__':
    main()
