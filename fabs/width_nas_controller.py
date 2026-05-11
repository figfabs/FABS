"""
Width-NAS controller. Per task: sample N candidate width tuples, score each
with a zero-cost proxy on a single train batch, return the top-K by score.

Validated on N=40 random CNNs / pMNIST task-0 (results/2026-04-27-proxy-correlation.md):
  plain  ρ=0.880, snip ρ=0.776, #params ρ=0.859 — clear Abdelfattah ρ≥0.7 bar.
  synflow/zen/zico/jacov fail to transfer at this scale.

Scope: this is a standalone candidate scorer, NOT a drop-in for FABSController
(5-action LSTM RL on splittable Conv2d). It returns architecture descriptors
(width tuples) — wiring into FABS pipeline is Phase 2.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .zero_proxy import (
    snip_score, plain_score, grad_norm_score, nwot_score,
    synflow_score, jacov_score, zen_score, zico_score,
)


PROXY_FNS = {
    'snip': lambda m, x, y, n_classes: snip_score(m, x, y, n_classes=n_classes),
    'plain': lambda m, x, y, n_classes: plain_score(m, x, y, n_classes=n_classes),
    'grad_norm': lambda m, x, y, n_classes: grad_norm_score(m, x, y, n_classes=n_classes),
    'nwot': lambda m, x, y, n_classes: nwot_score(m, x),
    'synflow': lambda m, x, y, n_classes: synflow_score(m, x),
    'jacov': lambda m, x, y, n_classes: jacov_score(m, x),
    'zen': lambda m, x, y, n_classes: zen_score(m, x),
    'zico': lambda m, x, y, n_classes: zico_score(m, x, y, n_classes=n_classes),
    'params': lambda m, x, y, n_classes: float(sum(p.numel() for p in m.parameters())),
}


class WidthCandidateNet(nn.Module):
    """Variable-width 4-conv CNN matching pMNIST 3x32x32 input.

    widths: list of per-layer output channel counts. len 3 or 4 supported.
    Each block: Conv3x3 + BN + ReLU + MaxPool2.
    Output: 1x1 conv head to n_classes (post-GAP).
    """

    def __init__(self, widths: List[int], n_classes: int = 10, in_channels: int = 3,
                 input_hw: int = 32):
        super().__init__()
        self.widths = list(widths)
        self.n_classes = n_classes
        c0 = in_channels
        layers: List[nn.Module] = []
        for w in self.widths:
            layers.append(nn.Conv2d(c0, w, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(w))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            c0 = w
        self.features = nn.Sequential(*layers)
        spatial_after = max(1, input_hw // (2 ** len(self.widths)))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(c0, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = x.flatten(1)
        return self.head(x)


def sample_widths(rng: random.Random,
                  choices: Tuple[int, ...] = (4, 8, 16, 24, 32),
                  n_layers_choices: Tuple[int, ...] = (3, 4)) -> List[int]:
    n_layers = rng.choice(n_layers_choices)
    return [rng.choice(choices) for _ in range(n_layers)]


class WidthNASController:
    def __init__(
        self,
        n_candidates: int = 64,
        top_k: int = 3,
        proxy: str = 'snip',
        choices: Tuple[int, ...] = (4, 8, 16, 24, 32),
        n_layers_choices: Tuple[int, ...] = (3, 4),
        score_batch_size: int = 64,
        n_classes: int = 10,
        input_hw: int = 32,
        in_channels: int = 3,
        device: str = 'cpu',
        seed: int = 0,
        verbose: bool = False,
    ):
        if proxy not in PROXY_FNS:
            raise ValueError(f'unknown proxy {proxy!r}; pick one of {list(PROXY_FNS)}')
        self.n_candidates = n_candidates
        self.top_k = top_k
        self.proxy = proxy
        self.proxy_fn = PROXY_FNS[proxy]
        self.choices = choices
        self.n_layers_choices = n_layers_choices
        self.score_batch_size = score_batch_size
        self.n_classes = n_classes
        self.input_hw = input_hw
        self.in_channels = in_channels
        self.device = device
        self.rng = random.Random(seed)
        self.verbose = verbose

    def _get_score_batch(self, train_loader) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = next(iter(train_loader))
        if x.size(0) > self.score_batch_size:
            x = x[:self.score_batch_size]
            y = y[:self.score_batch_size]
        return x.to(self.device), y.to(self.device)

    def search(self, train_loader) -> List[Dict]:
        """Sample candidates, score each, return list of top-K records sorted desc by score.

        Each record: {widths, score, n_params, rank}.
        """
        x, y = self._get_score_batch(train_loader)
        records: List[Dict] = []

        seen = set()
        attempts = 0
        max_attempts = self.n_candidates * 4
        while len(records) < self.n_candidates and attempts < max_attempts:
            attempts += 1
            widths = tuple(sample_widths(self.rng, self.choices, self.n_layers_choices))
            if widths in seen:
                continue
            seen.add(widths)

            try:
                model = WidthCandidateNet(
                    list(widths), n_classes=self.n_classes,
                    in_channels=self.in_channels, input_hw=self.input_hw,
                ).to(self.device)
            except Exception as e:
                if self.verbose:
                    print(f'  [width_nas] build fail widths={widths} err={e}')
                continue

            try:
                score = float(self.proxy_fn(model, x, y, self.n_classes))
            except Exception as e:
                if self.verbose:
                    print(f'  [width_nas] proxy fail widths={widths} err={e}')
                score = float('-inf')
            n_params = sum(p.numel() for p in model.parameters())

            records.append({
                'widths': list(widths),
                'score': score,
                'n_params': n_params,
            })

            del model
            if self.device == 'cuda':
                torch.cuda.empty_cache()

        # Filter NaN / -inf
        valid = [r for r in records if math.isfinite(r['score'])]
        valid.sort(key=lambda r: r['score'], reverse=True)
        for i, r in enumerate(valid):
            r['rank'] = i

        top = valid[:self.top_k]
        if self.verbose:
            print(f'  [width_nas] sampled={len(records)} valid={len(valid)} '
                  f'proxy={self.proxy} top_k={self.top_k}')
            for r in top:
                print(f'    widths={r["widths"]} score={r["score"]:.4g} '
                      f'params={r["n_params"]:,}')
        return top
