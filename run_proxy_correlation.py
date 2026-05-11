"""
Proxy correlation study on per-task pMNIST (task 0 = identity perm).

Generates N random small CNNs, scores each with 9 zero-cost proxies on a single
batch, then trains each fully on task-0. Reports Spearman ρ(proxy, final_acc).

Decisive test of whether Abdelfattah-style proxies transfer to our scale +
setting. ρ > 0.7 = transfer holds. ρ < 0.5 = doesn't transfer.

Single training (memory rule), iGPU.
"""
import sys, os, time, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import numpy as np
import torch
import torch.nn as nn

import config
config.N_CLASSES_PER_TASK = 10

from data.mnist_tasks import build_permuted_mnist
from fabs.zero_proxy import (
    synflow_score, jacov_score, snip_score, grad_norm_score,
    plain_score, nwot_score, zen_score, zico_score, vote_score,
)


class RandomCNN(nn.Module):
    """Variable-width 4-conv CNN for MNIST. Width per layer is randomized."""

    def __init__(self, widths, n_classes=10):
        super().__init__()
        self.widths = widths
        c0 = 3  # pMNIST loader emits 3x32x32
        layers = []
        for w in widths:
            layers.append(nn.Conv2d(c0, w, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(w))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            c0 = w
        self.features = nn.Sequential(*layers)
        # 32 -> 16 -> 8 -> 4 -> 2 with 4 maxpools
        self.spatial_after = max(1, 32 // (2 ** len(widths)))
        self.fc = nn.Linear(c0 * self.spatial_after * self.spatial_after, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)


def sample_widths(rng):
    """Sample 3-4 conv layer widths from {4,8,16,24,32}."""
    n_layers = rng.choice([3, 4])
    choices = [4, 8, 16, 24, 32]
    widths = [int(rng.choice(choices)) for _ in range(n_layers)]
    return widths


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def score_all_proxies(model, x_batch, y_batch, device):
    """Score one model with all 9 proxies. Returns dict. Uses fresh model copies
    where the proxy mutates state."""
    out = {}
    x = x_batch.to(device)
    y = y_batch.to(device)
    n_classes = 10

    def fresh():
        m = RandomCNN(model.widths, n_classes=n_classes).to(device)
        m.load_state_dict(model.state_dict())
        return m

    try:
        out['synflow'] = float(synflow_score(fresh(), x))
    except Exception as e:
        out['synflow'] = float('nan')
    try:
        out['jacov'] = float(jacov_score(fresh(), x))
    except Exception:
        out['jacov'] = float('nan')
    try:
        out['snip'] = float(snip_score(fresh(), x, y, n_classes=n_classes))
    except Exception:
        out['snip'] = float('nan')
    try:
        out['grad_norm'] = float(grad_norm_score(fresh(), x, y, n_classes=n_classes))
    except Exception:
        out['grad_norm'] = float('nan')
    try:
        out['plain'] = float(plain_score(fresh(), x, y, n_classes=n_classes))
    except Exception:
        out['plain'] = float('nan')
    try:
        out['nwot'] = float(nwot_score(fresh(), x))
    except Exception:
        out['nwot'] = float('nan')
    try:
        out['zen'] = float(zen_score(fresh(), x))
    except Exception:
        out['zen'] = float('nan')
    try:
        out['zico'] = float(zico_score(fresh(), x, y, n_classes=n_classes))
    except Exception:
        out['zico'] = float('nan')
    try:
        out['vote'] = float(vote_score(fresh(), x, y, n_classes=n_classes))
    except Exception:
        out['vote'] = float('nan')
    return out


def train_short(model, train_loader, test_loader, device, epochs=2,
                max_train_batches=200, max_test_batches=50):
    """Quick task-0 training. Returns final test acc."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        for i, (x, y) in enumerate(train_loader):
            if i >= max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
    # Eval
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i, (x, y) in enumerate(test_loader):
            if i >= max_test_batches:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def spearman(a, b):
    """Spearman ρ via numpy (no scipy)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b) | np.isinf(a) | np.isinf(b))
    a, b = a[mask], b[mask]
    if len(a) < 3:
        return float('nan'), 0
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float('nan'), len(a)
    rho = np.corrcoef(ra, rb)[0, 1]
    return float(rho), len(a)


def get_score_batch(loader, batch_size=64, device='cuda'):
    """Pull single batch for proxy scoring."""
    x, y = next(iter(loader))
    if x.size(0) > batch_size:
        x = x[:batch_size]
        y = y[:batch_size]
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--max-train-batches', type=int, default=200)
    parser.add_argument('--out', type=str,
                        default='results/proxy_correlation.json')
    args = parser.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'[device] {device}', flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.RandomState(args.seed)

    tasks = build_permuted_mnist(n_tasks=1, data_root='./data/mnist',
                                 n_classes_per_task=10)
    train_loader = tasks[0]['train_loader']
    test_loader = tasks[0]['test_loader']

    x_score, y_score = get_score_batch(train_loader, batch_size=64, device=device)

    records = []
    t0 = time.time()
    for i in range(args.n):
        widths = sample_widths(rng)
        torch.manual_seed(args.seed + i)
        model = RandomCNN(widths, n_classes=10).to(device)
        params = n_params(model)
        proxies = score_all_proxies(model, x_score, y_score, device)
        # Re-init for training (proxies mutate model)
        torch.manual_seed(args.seed + i)
        train_model = RandomCNN(widths, n_classes=10).to(device)
        t1 = time.time()
        acc = train_short(train_model, train_loader, test_loader, device,
                          epochs=args.epochs,
                          max_train_batches=args.max_train_batches)
        t2 = time.time()
        rec = dict(
            idx=i, widths=widths, n_params=params,
            proxies=proxies, final_acc=acc,
            train_seconds=t2 - t1,
        )
        records.append(rec)
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (args.n - i - 1)
        print(f'  [{i+1}/{args.n}] widths={widths} params={params:,} '
              f'acc={acc:.4f} train_s={t2-t1:.1f} '
              f'elapsed={elapsed:.0f}s eta={eta:.0f}s',
              flush=True)

        # Save incrementally
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump({'n': args.n, 'seed': args.seed,
                       'records': records}, f, indent=2)

    # Compute Spearman
    print(f'\n=== Spearman correlation vs final_acc ===', flush=True)
    proxy_names = ['synflow', 'jacov', 'snip', 'grad_norm', 'plain',
                   'nwot', 'zen', 'zico', 'vote']
    accs = [r['final_acc'] for r in records]
    correlations = {}
    print(f'{"proxy":<12} {"rho":>8} {"n":>4}')
    for pn in proxy_names:
        scores = [r['proxies'].get(pn, float('nan')) for r in records]
        rho, n_used = spearman(scores, accs)
        correlations[pn] = dict(rho=rho, n=n_used)
        print(f'{pn:<12} {rho:8.4f} {n_used:4d}')

    # Also #params baseline
    pcounts = [r['n_params'] for r in records]
    rho_p, n_p = spearman(pcounts, accs)
    correlations['_params_baseline'] = dict(rho=rho_p, n=n_p)
    print(f'{"#params":<12} {rho_p:8.4f} {n_p:4d}  (baseline)')

    final = {'n': args.n, 'seed': args.seed,
             'records': records, 'correlations': correlations}
    with open(args.out, 'w') as f:
        json.dump(final, f, indent=2)
    print(f'\nSaved -> {args.out}', flush=True)
    print(f'Total time: {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
