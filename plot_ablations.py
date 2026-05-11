"""
Plot ablation study results for FABS presentation.

Reads results/ablation_results.json and generates:
  1. Bar chart: Avg Accuracy, BWT, Forgetting per method
  2. Heatmap: Per-task accuracy matrix for each method
  3. Line plot: Task 0 retention across tasks (forgetting curve)
  4. Scatter: Accuracy vs parameter count (efficiency frontier)

Usage:
    python plot_ablations.py
    python plot_ablations.py --results results/ablation_results.json
"""
import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['figure.dpi'] = 150


METHOD_LABELS = {
    'fixed': 'Fixed (SGD)',
    'ewc': 'EWC',
    'firefly': 'Firefly Only',
    'bns': 'BNS Only',
    'adaxpert': 'AdaXpert Only',
    'fabs': 'FABS (Full)',
}

METHOD_COLORS = {
    'fixed': '#888888',
    'ewc': '#e6994d',
    'firefly': '#5dade2',
    'bns': '#a569bd',
    'adaxpert': '#48c9b0',
    'fabs': '#e74c3c',
}

METHOD_ORDER = ['fixed', 'ewc', 'firefly', 'bns', 'adaxpert', 'fabs']


def load_results(path):
    with open(path) as f:
        data = json.load(f)
    # Sort by METHOD_ORDER, skip missing
    methods = [m for m in METHOD_ORDER if m in data]
    return {m: data[m] for m in methods}


def plot_bar_metrics(results, out_dir):
    """Bar chart comparing Avg Accuracy, BWT, Forgetting."""
    methods = list(results.keys())
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    colors = [METHOD_COLORS.get(m, '#333') for m in methods]

    avg_acc = [results[m]['avg_accuracy'] * 100 for m in methods]
    bwt = [results[m]['backward_transfer'] * 100 for m in methods]
    forgetting = [results[m]['forgetting'] * 100 for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Avg Accuracy
    ax = axes[0]
    bars = ax.bar(labels, avg_acc, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Average Accuracy')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, avg_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    ax.tick_params(axis='x', rotation=30)

    # BWT
    ax = axes[1]
    bars = ax.bar(labels, bwt, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('BWT (%)')
    ax.set_title('Backward Transfer')
    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
    for bar, val in zip(bars, bwt):
        y = bar.get_height()
        offset = -3 if y < 0 else 1
        ax.text(bar.get_x() + bar.get_width() / 2, y + offset,
                f'{val:.1f}', ha='center', va='bottom' if y >= 0 else 'top', fontsize=9)
    ax.tick_params(axis='x', rotation=30)

    # Forgetting
    ax = axes[2]
    bars = ax.bar(labels, forgetting, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Forgetting (%)')
    ax.set_title('Forgetting')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, forgetting):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    ax.tick_params(axis='x', rotation=30)

    fig.suptitle('FABS Ablation Study — Permuted MNIST', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'ablation_bars.png'), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved ablation_bars.png')


def plot_forgetting_curve(results, out_dir):
    """Line plot: Task 0 accuracy after each subsequent task."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for method, data in results.items():
        acc_matrix = data.get('acc_matrix')
        if not acc_matrix:
            continue
        # Task 0 accuracy after training task t
        t0_accs = [acc_matrix[t][0] * 100 for t in range(len(acc_matrix))]
        ax.plot(range(len(t0_accs)), t0_accs,
                marker='o', linewidth=2, markersize=6,
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method, '#333'))

    ax.set_xlabel('After Training Task t')
    ax.set_ylabel('Task 0 Accuracy (%)')
    ax.set_title('Task 0 Retention (Forgetting Curve)')
    ax.set_ylim(0, 105)
    ax.set_xticks(range(max(len(d.get('acc_matrix', [])) for d in results.values())))
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'forgetting_curve.png'), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved forgetting_curve.png')


def plot_accuracy_heatmaps(results, out_dir):
    """Heatmap: per-task accuracy matrix for each method, side by side."""
    methods_with_matrix = {m: d for m, d in results.items() if d.get('acc_matrix')}
    n = len(methods_with_matrix)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (method, data) in zip(axes, methods_with_matrix.items()):
        matrix = data['acc_matrix']
        T = len(matrix)
        # Pad to square (upper-triangular: only evaluated on tasks seen so far)
        full = np.full((T, T), np.nan)
        for t, accs in enumerate(matrix):
            for j, a in enumerate(accs):
                full[t][j] = a * 100

        im = ax.imshow(full, vmin=0, vmax=100, cmap='RdYlGn', aspect='equal')
        ax.set_xlabel('Task j')
        ax.set_ylabel('After Task t')
        ax.set_title(METHOD_LABELS.get(method, method))
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))

        # Annotate cells
        for t in range(T):
            for j in range(T):
                if not np.isnan(full[t][j]):
                    color = 'white' if full[t][j] < 40 else 'black'
                    ax.text(j, t, f'{full[t][j]:.0f}', ha='center', va='center',
                            fontsize=9, color=color)

    fig.suptitle('Per-Task Accuracy Matrix (%) — Rows: after training task t, Cols: task j',
                 fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.8, label='Accuracy (%)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'accuracy_heatmaps.png'), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved accuracy_heatmaps.png')


def plot_accuracy_vs_params(results, out_dir):
    """Scatter: final avg accuracy vs parameter count."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for method, data in results.items():
        ax.scatter(data['n_params'] / 1000, data['avg_accuracy'] * 100,
                   s=120, color=METHOD_COLORS.get(method, '#333'),
                   edgecolors='black', linewidth=0.5, zorder=3,
                   label=METHOD_LABELS.get(method, method))
        ax.annotate(METHOD_LABELS.get(method, method),
                    (data['n_params'] / 1000, data['avg_accuracy'] * 100),
                    textcoords='offset points', xytext=(8, 5), fontsize=9)

    ax.set_xlabel('Parameters (K)')
    ax.set_ylabel('Average Accuracy (%)')
    ax.set_title('Accuracy vs Model Size')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'accuracy_vs_params.png'), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved accuracy_vs_params.png')


def plot_all_tasks_final(results, out_dir):
    """Grouped bar: final accuracy on each task, grouped by method."""
    methods_with_accs = {m: d for m, d in results.items() if d.get('final_accs')}
    if not methods_with_accs:
        return

    n_tasks = max(len(d['final_accs']) for d in methods_with_accs.values())
    n_methods = len(methods_with_accs)
    x = np.arange(n_tasks)
    width = 0.8 / n_methods

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (method, data) in enumerate(methods_with_accs.items()):
        accs = [a * 100 for a in data['final_accs']]
        # Pad if needed
        while len(accs) < n_tasks:
            accs.append(0)
        ax.bar(x + i * width, accs, width,
               label=METHOD_LABELS.get(method, method),
               color=METHOD_COLORS.get(method, '#333'),
               edgecolor='black', linewidth=0.3)

    ax.set_xlabel('Task')
    ax.set_ylabel('Final Accuracy (%)')
    ax.set_title('Final Per-Task Accuracy (After All Tasks Trained)')
    ax.set_xticks(x + width * (n_methods - 1) / 2)
    ax.set_xticklabels([f'T{i}' for i in range(n_tasks)])
    ax.set_ylim(0, 105)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'final_per_task.png'), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved final_per_task.png')


def main():
    parser = argparse.ArgumentParser(description='Plot FABS ablation results')
    parser.add_argument('--results', type=str, default='results/ablation_results.json')
    parser.add_argument('--out', type=str, default='results/plots')
    args = parser.parse_args()

    results = load_results(args.results)
    os.makedirs(args.out, exist_ok=True)

    print(f'Loaded {len(results)} methods: {list(results.keys())}')
    print(f'Generating plots in {args.out}/')

    plot_bar_metrics(results, args.out)
    plot_forgetting_curve(results, args.out)
    plot_accuracy_heatmaps(results, args.out)
    plot_accuracy_vs_params(results, args.out)
    plot_all_tasks_final(results, args.out)

    print(f'\nDone. {len(os.listdir(args.out))} plots in {args.out}/')


if __name__ == '__main__':
    main()
