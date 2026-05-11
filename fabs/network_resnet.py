"""FABS on Reduced ResNet-18 (Lopez-Paz/Ranzato 2017 GEM/AGEM spec).

Architecture: nf=20, 4 stages × 2 BasicBlocks, ~1.095M params on CIFAR.
Channel layout: 20 -> 20 -> 40 -> 80 -> 160 (stage outputs).

Splittable scope (intra-block only):
    Each BasicBlock has main path: conv1 -> bn1 -> relu -> conv2 -> bn2.
    Plus shortcut: Identity OR Conv1x1+BN (when stride>1 OR channel mismatch).
    Plus addition + final relu.

    To preserve residual channel matching (conv2_out = shortcut_out always)
    only conv1 is splittable. conv1 grows internally → conv2 input grows
    correspondingly via passive_grow → conv2 output (= block output) stays
    fixed at the stage's nominal channel count. Stem, conv2, shortcut.conv,
    and head all stay can_split=False.

This means: 8 splittable convs total (one per BasicBlock's conv1), 8
next_layers entries (each pointing to its own block's conv2). Head and
shortcuts never grow.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD

import sp


def _build_resnet18(nf: int = 20, n_classes: int = 2) -> Tuple[nn.ModuleList, Dict[int, List[int]], List[int], List[Tuple[str, ...]]]:
    """Build flat ModuleList for splittable ResNet-18.

    Returns:
        net: flat nn.ModuleList. Each entry is sp.Conv2d, nn.BatchNorm2d,
             nn.Identity, or sp.Conv2d (shortcut). Forward reconstructs
             residual flow via the `block_layout` map.
        next_layers: maps splittable layer_idx -> [layer_idx of conv2 in same block]
        layers_to_split: list of conv1 indices (8 entries)
        block_layout: list of tuples describing each block's components.
            ('stem', stem_conv_idx, stem_bn_idx)
            ('block', conv1_idx, bn1_idx, conv2_idx, bn2_idx, shortcut_kind,
             shortcut_conv_idx_or_-1, shortcut_bn_idx_or_-1, stride)
            ('head', head_idx)
    """
    net = nn.ModuleList()
    layout: List[Tuple] = []

    # Stem: Conv(3, nf, 3x3, padding=1) + BN + ReLU (relu in forward)
    net.append(sp.Conv2d(3, nf, kernel_size=3, padding=1, actv_fn='none', has_bn=True, can_split=False))
    stem_idx = len(net) - 1
    layout.append(('stem', stem_idx))

    stage_planes = [nf, nf * 2, nf * 4, nf * 8]
    in_c = nf
    for stage, out_c in enumerate(stage_planes):
        for blk in range(2):
            stride = 2 if (stage > 0 and blk == 0) else 1

            # conv1: splittable
            net.append(sp.Conv2d(in_c, out_c, kernel_size=3, stride=stride,
                                 padding=1, actv_fn='none', has_bn=True,
                                 can_split=True, bias=False))
            conv1_idx = len(net) - 1

            # conv2: NOT splittable (output must equal block output)
            net.append(sp.Conv2d(out_c, out_c, kernel_size=3, stride=1,
                                 padding=1, actv_fn='none', has_bn=True,
                                 can_split=False, bias=False))
            conv2_idx = len(net) - 1

            # shortcut: Identity if stride==1 and in_c==out_c, else Conv1x1+BN
            if stride != 1 or in_c != out_c:
                net.append(sp.Conv2d(in_c, out_c, kernel_size=1, stride=stride,
                                     padding=0, actv_fn='none', has_bn=True,
                                     can_split=False, bias=False))
                shortcut_idx = len(net) - 1
                shortcut_kind = 'conv'
            else:
                net.append(nn.Identity())
                shortcut_idx = len(net) - 1
                shortcut_kind = 'identity'

            layout.append(('block', conv1_idx, conv2_idx,
                           shortcut_kind, shortcut_idx, stride))
            in_c = out_c

    # Head: GAP + Linear (use Conv1x1 sp module non-splittable for consistency)
    # Use Linear directly — head ops post-GAP/flatten.
    net.append(nn.AdaptiveAvgPool2d(1))
    pool_idx = len(net) - 1
    net.append(nn.Linear(stage_planes[-1], n_classes))
    head_idx = len(net) - 1
    layout.append(('head', pool_idx, head_idx))

    # next_layers: conv1 of each block grows -> conv2's input must grow
    next_layers: Dict[int, List[int]] = {}
    layers_to_split: List[int] = []
    for entry in layout:
        if entry[0] == 'block':
            _, conv1_idx, conv2_idx, _, _, _ = entry
            next_layers[conv1_idx] = [conv2_idx]
            layers_to_split.append(conv1_idx)

    return net, next_layers, layers_to_split, layout


class FABSResNet18(sp.SpNet):
    """Reduced ResNet-18 wired into FABS splittable infrastructure.

    Only conv1 of each BasicBlock is splittable; conv2 stays fixed-width
    so residual addition's channel-match invariant holds without growing
    shortcuts. See module docstring.
    """

    def __init__(self, n_classes: int, device, nf: int = 20,
                 grow_ratio: float = 0.35, granularity: int = 3):
        super().__init__()
        self.device = device
        self.grow_ratio = grow_ratio
        self.granularity = granularity
        self.verbose = False

        import types
        self.config = types.SimpleNamespace(model='resnet18', granularity=granularity)

        self.net, self.next_layers, self.layers_to_split, self._layout = _build_resnet18(
            nf=nf, n_classes=n_classes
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

    def _block_forward(self, x, conv1_idx, conv2_idx, shortcut_kind, shortcut_idx,
                       use_spffn=False, alpha=-1.0):
        """Run a single BasicBlock. main path + shortcut + add + relu."""
        conv1 = self.net[conv1_idx]
        conv2 = self.net[conv2_idx]

        # main path
        if use_spffn and isinstance(conv1, sp.SpModule) and conv1_idx in self.layers_to_split:
            out = conv1.spffn_forward(x, alpha=alpha)
        else:
            out = conv1(x)
        out = F.relu(out, inplace=False)
        out = conv2(out)

        # shortcut
        if shortcut_kind == 'conv':
            sc = self.net[shortcut_idx](x)
        else:
            sc = self.net[shortcut_idx](x)  # Identity

        out = out + sc
        return F.relu(out, inplace=False)

    def _full_forward(self, x, use_spffn=False, alpha=-1.0):
        for entry in self._layout:
            if entry[0] == 'stem':
                _, stem_idx = entry
                stem = self.net[stem_idx]
                x = stem(x)
                x = F.relu(x, inplace=False)
            elif entry[0] == 'block':
                _, conv1_idx, conv2_idx, sk, sc_idx, _ = entry
                x = self._block_forward(x, conv1_idx, conv2_idx, sk, sc_idx,
                                        use_spffn=use_spffn, alpha=alpha)
            elif entry[0] == 'head':
                _, pool_idx, head_idx = entry
                x = self.net[pool_idx](x)
                x = x.view(x.shape[0], -1)
                x = self.net[head_idx](x)
        return x

    def forward(self, x):
        return self._full_forward(x, use_spffn=False)

    def spffn_forward(self, x, alpha: float = -1.0):
        return self._full_forward(x, use_spffn=True, alpha=alpha)

    def spffn_loss_fn(self, x, y, alpha: float = -1.0):
        return self.criterion(self.spffn_forward(x, alpha=alpha), y)

    def loss_fn(self, x, y):
        return self.criterion(self.forward(x), y)

    def get_penultimate_features(self, x):
        with torch.no_grad():
            for entry in self._layout[:-1]:
                if entry[0] == 'stem':
                    _, stem_idx = entry
                    x = F.relu(self.net[stem_idx](x), inplace=False)
                elif entry[0] == 'block':
                    _, conv1_idx, conv2_idx, sk, sc_idx, _ = entry
                    x = self._block_forward(x, conv1_idx, conv2_idx, sk, sc_idx)
            # head: GAP + flatten only (skip linear)
            head_entry = self._layout[-1]
            _, pool_idx, _ = head_entry
            x = self.net[pool_idx](x)
            x = x.view(x.shape[0], -1)
        return x

    def get_layer_weights(self) -> Dict[int, torch.Tensor]:
        weights = {}
        for idx in self.layers_to_split:
            layer = self.net[idx]
            weights[idx] = layer.module.weight.data.clone()
        return weights

    def load_layer_weights(self, layer_idx, weights, action):
        layer = self.net[layer_idx]
        if not hasattr(layer, 'module'):
            return
        curr_w = layer.module.weight.data

        if action in ('adapt', 'new'):
            return

        slices = tuple(
            slice(0, min(c, r))
            for c, r in zip(curr_w.shape, weights.shape)
        )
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
            layer = self.net[layer_idx]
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
                if c in split_set:
                    mask[c] = False
                else:
                    mask[c] = True

            self.frozen_channels[layer_idx] = mask

    def zero_frozen_grads(self):
        for layer_idx, mask in self.frozen_channels.items():
            layer = self.net[layer_idx]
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
        # Head is nn.Linear; grow output by n_new_classes
        head_entry = self._layout[-1]
        _, _, head_idx = head_entry
        head: nn.Linear = self.net[head_idx]
        in_features = head.in_features
        old_out = head.out_features
        new_head = nn.Linear(in_features, old_out + n_new_classes).to(self.device)
        with torch.no_grad():
            new_head.weight[:old_out] = head.weight
            if head.bias is not None and new_head.bias is not None:
                new_head.bias[:old_out] = head.bias
        self.net[head_idx] = new_head
        self.create_optimizer()

    def spffn(self, dataset, n_batches):
        from torch.optim import RMSprop
        v_params = []

        # Each conv1 is independent — its in_c stays fixed (block input dim
        # frozen). Output growth is intra-block: passes to conv2's input only.
        # No chain across blocks; ein stays 0 for every conv1 since stem is
        # not splittable and previous block's output is also fixed.
        # Pair: pre-grow conv2's input (passive partner) to match conv1's K.
        for layer_idx in self.layers_to_split:
            sp_layer = self.net[layer_idx]
            n_new_out = sp_layer.K
            sp_layer.spffn_add_new(
                enlarge_in=False, enlarge_out=True,
                n_new_out=n_new_out, n_new_in=0,
            )
            sp_layer.spffn_reset()
            if sp_layer.can_split:
                v_params += [sp_layer.v]
            if sp_layer.eout > 0:
                v_params += [sp_layer.vno]

            # Pre-grow conv2's input dim to match conv1's eout for spffn_forward
            for next_idx in self.next_layers[layer_idx]:
                conv2 = self.net[next_idx]
                conv2.spffn_add_new(
                    enlarge_in=True, enlarge_out=False,
                    n_new_in=n_new_out, n_new_out=0,
                )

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
                self.net[idx].spffn_penalty()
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
                    self.net[i].spffn_update_w(self.granularity * n_batches, output=False)
