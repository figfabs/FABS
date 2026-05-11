"""FABS MLP backbone for permuted-MNIST domain-IL.

Strategy: implement MLP layers as 1×1 convolutions over [B, C, 1, 1] tensors.
Mathematically identical to nn.Linear; lets us reuse all sp.Conv2d Firefly
splitting machinery (spffn_active_grow, spffn_passive_grow, BN handling,
freeze masks, etc.) without writing a separate sp.Linear class.

Input shape: pMNIST data is padded to [B, 3, 32, 32] in this codebase
(`data/mnist_tasks.py`). We flatten to [B, 3*32*32, 1, 1] = [B, 3072, 1, 1]
before feeding the first 1×1 conv. Output of last 1×1 conv is squeezed back
to [B, n_classes] for the loss.

Architecture (Mammoth-standard mnistmlp shape, adapted to 3072-input):
    Linear(3072, 1000) + BN + ReLU      -- splittable
    Linear(1000, 1000) + BN + ReLU      -- splittable
    Linear(1000, n_classes)              -- non-splittable head
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import Dict
import torch
import torch.nn as nn
from torch.optim import SGD, RMSprop

import sp


def sp_mlp(n_classes=10, in_features=3 * 32 * 32, hidden=1000):
    """Build flat ModuleList for splittable MLP via 1x1 convs."""
    next_layers = {}
    net = nn.ModuleList()

    # Layer 0: 1x1 conv from in_features -> hidden, splittable
    net.append(sp.Conv2d(in_features, hidden, kernel_size=1, padding=0,
                         actv_fn='relu', has_bn=True, can_split=True, bias=False))
    # Layer 1: 1x1 conv from hidden -> hidden, splittable
    net.append(sp.Conv2d(hidden, hidden, kernel_size=1, padding=0,
                         actv_fn='relu', has_bn=True, can_split=True, bias=False))
    # Layer 2: 1x1 conv head from hidden -> n_classes, non-splittable
    net.append(sp.Conv2d(hidden, n_classes, kernel_size=1, padding=0,
                         actv_fn='none', has_bn=False, can_split=False, bias=True))

    next_layers[0] = [1]
    next_layers[1] = [2]
    layer2split = [0, 1]
    return net, next_layers, layer2split


class FABSMlpNet(sp.SpNet):
    """MLP-via-1x1-conv FABS backbone for pMNIST (or any flatten-friendly task).

    Forward: flatten input to [B, in_features, 1, 1] -> stack of 1x1 sp.Conv2d
    layers -> squeeze to [B, n_classes].
    """

    def __init__(self, n_classes: int, device, in_features: int = 3 * 32 * 32,
                 hidden: int = 1000, grow_ratio: float = 0.35,
                 granularity: int = 3):
        super().__init__()
        self.device = device
        self.in_features = in_features
        self.hidden = hidden
        self.grow_ratio = grow_ratio
        self.granularity = granularity
        self.verbose = False

        import types
        self.config = types.SimpleNamespace(model='mlp', granularity=granularity)

        self.net, self.next_layers, self.layers_to_split = sp_mlp(
            n_classes=n_classes, in_features=in_features, hidden=hidden,
        )
        self.net = self.net.to(device)

        self.criterion = nn.CrossEntropyLoss()
        self.create_optimizer()

        self.frozen_channels: Dict[int, torch.Tensor] = {}

    def create_optimizer(self):
        self.optimizer = SGD(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=0.01,
            momentum=0.9,
            weight_decay=1e-4,
        )

    def _flatten_input(self, x):
        # [B, 3, 32, 32] -> [B, 3072, 1, 1]
        B = x.shape[0]
        return x.view(B, -1, 1, 1)

    def forward(self, x):
        x = self._flatten_input(x)
        for layer in self.net:
            x = layer(x)
        return x.view(x.shape[0], -1)

    def spffn_forward(self, x, alpha: float = -1.0):
        x = self._flatten_input(x)
        split_set = set(self.layers_to_split)
        for i, layer in enumerate(self.net):
            if isinstance(layer, sp.SpModule) and i in split_set:
                sp_layer: sp.Conv2d = layer
                x = sp_layer.spffn_forward(x, alpha=alpha)
            else:
                x = layer(x)
        return x.view(x.shape[0], -1)

    def spffn_loss_fn(self, x, y, alpha: float = -1.0):
        return self.criterion(self.spffn_forward(x, alpha=alpha), y)

    def loss_fn(self, x, y):
        return self.criterion(self.forward(x), y)

    def get_penultimate_features(self, x):
        with torch.no_grad():
            x = self._flatten_input(x)
            for layer in list(self.net)[:-1]:
                x = layer(x)
            x = x.view(x.shape[0], -1)
        return x

    def get_layer_weights(self) -> Dict[int, torch.Tensor]:
        weights = {}
        for idx in self.layers_to_split:
            layer: sp.Conv2d = self.net[idx]
            weights[idx] = layer.module.weight.data.clone()
        return weights

    def load_layer_weights(self, layer_idx, weights, action):
        # Same as FABSNet.load_layer_weights — copied verbatim for consistency.
        layer: sp.Conv2d = self.net[layer_idx]
        curr_w = layer.module.weight.data
        if action in ('adapt', 'new'):
            return
        slices = tuple(slice(0, min(c, r))
                       for c, r in zip(curr_w.shape, weights.shape))
        frozen_mask = self.frozen_channels.get(layer_idx)
        with torch.no_grad():
            if action == 'reuse':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c + 1),) + slices[1:]
                        curr_w[c_slices] = weights[c_slices].to(curr_w.device)
                else:
                    curr_w[slices] = weights[slices].to(curr_w.device)
            elif action == 'fuse':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c + 1),) + slices[1:]
                        curr_w[c_slices] = (curr_w[c_slices] + weights[c_slices].to(curr_w.device)) / 2.0
                else:
                    curr_w[slices] = (curr_w[slices] + weights[slices].to(curr_w.device)) / 2.0
            elif action == 'mask':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c + 1),) + slices[1:]
                        curr_w[c_slices] *= torch.sigmoid(weights[c_slices].to(curr_w.device))
                else:
                    curr_w[slices] *= torch.sigmoid(weights[slices].to(curr_w.device))

    def freeze_non_split_channels(self, split_info):
        for layer_idx in self.layers_to_split:
            layer: sp.Conv2d = self.net[layer_idx]
            C_out = layer.module.weight.shape[0]
            if layer_idx in split_info:
                n_split, n_new, split_idx = split_info[layer_idx]
                C_old = C_out - n_split - n_new
            else:
                continue
            split_set = set(split_idx.tolist()) if split_idx is not None else set()
            if layer_idx in self.frozen_channels:
                old_mask = self.frozen_channels[layer_idx]
                if old_mask.shape[0] < C_out:
                    extension = torch.zeros(C_out - old_mask.shape[0], dtype=torch.bool)
                    mask = torch.cat([old_mask, extension])
                else:
                    mask = old_mask[:C_out].clone()
            else:
                mask = torch.zeros(C_out, dtype=torch.bool)
            for c in range(C_old):
                mask[c] = (c not in split_set)
            self.frozen_channels[layer_idx] = mask

    def zero_frozen_grads(self):
        for layer_idx, mask in self.frozen_channels.items():
            layer: sp.Conv2d = self.net[layer_idx]
            C_out = layer.module.weight.shape[0]
            n = min(mask.shape[0], C_out)
            m = mask[:n]
            weight = layer.module.weight
            if weight.grad is not None:
                weight.grad.data[:n][m] = 0.0
            if layer.has_bias and layer.module.bias is not None:
                if layer.module.bias.grad is not None:
                    layer.module.bias.grad.data[:n][m] = 0.0
            if layer.has_bn:
                bn = layer.bn
                bn_n = min(n, bn.weight.shape[0])
                bn_m = mask[:bn_n]
                if bn.weight.grad is not None:
                    bn.weight.grad.data[:bn_n][bn_m] = 0.0
                if bn.bias.grad is not None:
                    bn.bias.grad.data[:bn_n][bn_m] = 0.0

    def grow_output(self, n_new_classes):
        last_layer: sp.Conv2d = self.net[-1]
        for _ in range(n_new_classes):
            last_layer.rdinit_grow_output()
        self.create_optimizer()

    def spffn(self, dataset, n_batches):
        v_params = []
        split_set = set(self.layers_to_split)
        last_split_idx = max(self.layers_to_split)

        prev_eout = 0
        for i, layer in enumerate(self.net):
            if isinstance(layer, sp.SpModule) and i in split_set:
                sp_layer: sp.Conv2d = layer
                enlarge_in = (i > 0)
                enlarge_out = (i < last_split_idx)
                n_new_out = sp_layer.K if enlarge_out else 0
                n_new_in = prev_eout if enlarge_in else 0
                sp_layer.spffn_add_new(
                    enlarge_in=enlarge_in, enlarge_out=enlarge_out,
                    n_new_out=n_new_out, n_new_in=n_new_in,
                )
                sp_layer.spffn_reset()
                if sp_layer.can_split:
                    v_params += [sp_layer.v]
                if enlarge_in and sp_layer.ein > 0:
                    v_params += [sp_layer.vni]
                if enlarge_out and sp_layer.eout > 0:
                    v_params += [sp_layer.vno]
                prev_eout = sp_layer.eout

        opt_v = RMSprop(nn.ParameterList(v_params), lr=1e-3, momentum=0.1, alpha=0.9)
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2)

        for _i, (x, y) in enumerate(loader):
            if _i >= n_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            loss = self.spffn_loss_fn(x, y)
            opt_v.zero_grad()
            loss.backward()
            for idx in self.layers_to_split:
                sp_l: sp.Conv2d = self.net[idx]
                sp_l.spffn_penalty()
            opt_v.step()

        import numpy as np
        alphas = np.linspace(0, 1, self.granularity * 2 + 1)
        for alpha_val in alphas[1::2]:
            for _j, (x, y) in enumerate(loader):
                if _j >= n_batches:
                    break
                x, y = x.to(self.device), y.to(self.device)
                loss = self.spffn_loss_fn(x, y, alpha=float(alpha_val))
                opt_v.zero_grad()
                loss.backward()
                for i in self.layers_to_split:
                    sp_li: sp.Conv2d = self.net[i]
                    sp_li.spffn_update_w(self.granularity * n_batches, output=False)
