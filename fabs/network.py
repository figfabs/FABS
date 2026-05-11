import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, RMSprop
from typing import Dict

import sp


###############################################################################
#
# Small CNN builder for CIFAR-10
#
###############################################################################

def sp_small_cnn(n_classes=2, dimh=32, method='none'):
    """
    4-conv backbone for CIFAR-10. Much lighter than VGG-11.
    3 splittable conv layers + 1 output conv (not splittable).
    After 3 MaxPools: 32x32 -> 16x16 -> 8x8 -> 4x4.
    """
    next_layers = {}
    net = nn.ModuleList()

    # Layer 0: Conv(3, dimh, 3x3) + BN + ReLU [splittable]
    net.append(sp.Conv2d(3, dimh, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    # Layer 1: MaxPool
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    # Layer 2: Conv(dimh, dimh*2, 3x3) + BN + ReLU [splittable]
    net.append(sp.Conv2d(dimh, dimh * 2, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    # Layer 3: MaxPool
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    # Layer 4: Conv(dimh*2, dimh*2, 3x3) + BN + ReLU [splittable]
    net.append(sp.Conv2d(dimh * 2, dimh * 2, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    # Layer 5: MaxPool
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    # Layer 6: global average pool to 1x1
    net.append(nn.AdaptiveAvgPool2d(1))
    # Layer 7: output head 1x1 conv (not splittable)
    net.append(sp.Conv2d(dimh * 2, n_classes, kernel_size=1, padding=0, actv_fn='none', can_split=False))

    # next_layers maps each splittable layer to the next layer that needs
    # passive splitting when the current layer grows
    next_layers[0] = [2]
    next_layers[2] = [4]
    next_layers[4] = [7]
    layer2split = [0, 2, 4]

    return net, next_layers, layer2split


def sp_small_cnn_widths(widths, n_classes=2):
    """3-splittable-conv backbone with per-layer widths.

    widths: 3-list of int, output channels per splittable conv.
    Same topology as sp_small_cnn but width per layer is decoupled.
    Used by Width-NAS controller (option B: lock-at-task-0).
    """
    assert len(widths) == 3, f'sp_small_cnn_widths expects 3 widths, got {len(widths)}'
    w0, w1, w2 = widths
    next_layers = {}
    net = nn.ModuleList()

    net.append(sp.Conv2d(3, w0, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    net.append(sp.Conv2d(w0, w1, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    net.append(sp.Conv2d(w1, w2, kernel_size=3, padding=1, actv_fn='relu', has_bn=True))
    net.append(nn.MaxPool2d(kernel_size=2, stride=2))
    net.append(nn.AdaptiveAvgPool2d(1))
    net.append(sp.Conv2d(w2, n_classes, kernel_size=1, padding=0, actv_fn='none', can_split=False))

    next_layers[0] = [2]
    next_layers[2] = [4]
    next_layers[4] = [7]
    layer2split = [0, 2, 4]

    return net, next_layers, layer2split


###############################################################################
#
# FABSNet
#
###############################################################################

class FABSNet(sp.SpNet):
    def __init__(self, n_classes, device, dim_hidden=32, grow_ratio=0.35, granularity=3,
                 widths=None):
        super().__init__()
        self.device = device
        self.grow_ratio = grow_ratio
        self.granularity = granularity
        self.verbose = False

        # SpNet.split() reads self.config.model to decide grouping
        import types
        self.config = types.SimpleNamespace(model='small_cnn', granularity=granularity)

        if widths is not None:
            self.net, self.next_layers, self.layers_to_split = sp_small_cnn_widths(
                widths=widths, n_classes=n_classes
            )
        else:
            self.net, self.next_layers, self.layers_to_split = sp_small_cnn(
                n_classes=n_classes, dimh=dim_hidden, method='fireflyn'
            )
        self.net = self.net.to(device)

        self.criterion = nn.CrossEntropyLoss()
        self.create_optimizer()

        # Selective neuron freezing: maps layer_idx -> bool tensor [C_out]
        # True = frozen (grad zeroed after backward)
        self.frozen_channels: Dict[int, torch.Tensor] = {}

    def create_optimizer(self):
        self.optimizer = SGD(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=0.01,
            momentum=0.9,
            weight_decay=1e-4,
        )

    def forward(self, x):
        for layer in self.net:
            x = layer(x)
        x = x.view(x.shape[0], -1)
        return x

    def spffn_forward(self, x, alpha: float = -1.0):
        split_set = set(self.layers_to_split)
        for i, layer in enumerate(self.net):
            if isinstance(layer, sp.SpModule) and i in split_set:
                sp_layer: sp.Conv2d = layer
                x = sp_layer.spffn_forward(x, alpha=alpha)
            else:
                x = layer(x)
        x = x.view(x.shape[0], -1)
        return x

    def spffn_loss_fn(self, x, y, alpha: float = -1.0):
        out = self.spffn_forward(x, alpha=alpha)
        return self.criterion(out, y)

    def loss_fn(self, x, y):
        out = self.forward(x)
        return self.criterion(out, y)

    def get_penultimate_features(self, x):
        with torch.no_grad():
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
        layer: sp.Conv2d = self.net[layer_idx]
        curr_w = layer.module.weight.data

        if action in ('adapt', 'new'):
            return

        # Build slices covering the overlapping region between the
        # current layer's weight tensor and the stored weights.
        # After Firefly splits the shapes may differ; we transfer
        # whatever overlaps and leave the rest untouched.
        slices = tuple(
            slice(0, min(c, r))
            for c, r in zip(curr_w.shape, weights.shape)
        )

        # Skip frozen output channels — don't overwrite old-task neurons
        frozen_mask = self.frozen_channels.get(layer_idx)

        with torch.no_grad():
            if action == 'reuse':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c+1),) + slices[1:]
                        curr_w[c_slices] = weights[c_slices].to(curr_w.device)
                else:
                    curr_w[slices] = weights[slices].to(curr_w.device)
            elif action == 'fuse':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c+1),) + slices[1:]
                        curr_w[c_slices] = (curr_w[c_slices] + weights[c_slices].to(curr_w.device)) / 2.0
                else:
                    curr_w[slices] = (curr_w[slices] + weights[slices].to(curr_w.device)) / 2.0
            elif action == 'mask':
                if frozen_mask is not None:
                    n_out = slices[0].stop
                    for c in range(n_out):
                        if c < frozen_mask.shape[0] and frozen_mask[c]:
                            continue
                        c_slices = (slice(c, c+1),) + slices[1:]
                        curr_w[c_slices] *= torch.sigmoid(weights[c_slices].to(curr_w.device))
                else:
                    curr_w[slices] *= torch.sigmoid(weights[slices].to(curr_w.device))

    def freeze_non_split_channels(self, split_info: Dict[int, tuple]):
        """After a task, freeze all output channels that were NOT split/grown.

        split_info: dict from split() — maps layer_idx to (n_split, n_new)
            where n_split = number of neurons that were split (duplicated),
            n_new = number of brand-new neurons added.
        After splitting, the channel layout is:
            [0 : C_old] = original channels (some were split in-place)
            [C_old : C_old+n_split] = split copies
            [C_old+n_split : ] = new neurons
        We freeze original channels that were NOT in split_idx, because
        those weren't modified and should preserve prior-task knowledge.
        Split copies and new neurons stay trainable for the current task.
        """
        for layer_idx in self.layers_to_split:
            layer: sp.Conv2d = self.net[layer_idx]
            C_out = layer.module.weight.shape[0]

            if layer_idx in split_info:
                n_split, n_new, split_idx = split_info[layer_idx]
                C_old = C_out - n_split - n_new
            else:
                # Layer wasn't split this round — leave mask unchanged.
                # Previous behavior froze the whole layer, which compounded
                # across tasks into a fully-frozen network.
                continue

            # Convert split_idx to a set for O(1) lookup
            split_set = set(split_idx.tolist()) if split_idx is not None else set()

            # Start with existing frozen mask or create new one
            if layer_idx in self.frozen_channels:
                old_mask = self.frozen_channels[layer_idx]
                # Extend mask for any new channels (they start unfrozen)
                if old_mask.shape[0] < C_out:
                    extension = torch.zeros(C_out - old_mask.shape[0], dtype=torch.bool)
                    mask = torch.cat([old_mask, extension])
                else:
                    mask = old_mask[:C_out].clone()
            else:
                mask = torch.zeros(C_out, dtype=torch.bool)

            # Freeze all original channels that were NOT split
            for c in range(C_old):
                if c in split_set:
                    mask[c] = False  # unfreeze — this neuron was split, needs to adapt
                else:
                    mask[c] = True

            # Split copies [C_old : C_old+n_split] stay trainable (False)
            # New neurons [C_old+n_split :] stay trainable (False)

            self.frozen_channels[layer_idx] = mask

    def zero_frozen_grads(self):
        """Zero out gradients for frozen channels. Call after loss.backward().

        The mask may be shorter than the current layer size if the layer
        grew (via split) after the mask was last updated.  Channels beyond
        the mask length are treated as unfrozen (trainable).
        """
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

        # First pass: compute each layer's eout so the *next* layer can
        # use it as ein.  This avoids the channel mismatch that occurs
        # when adjacent layers have different K values (K = out_channels // 2).
        prev_eout = 0  # tracks the previous splittable layer's output growth
        for i, layer in enumerate(self.net):
            if isinstance(layer, sp.SpModule) and i in split_set:
                sp_layer: sp.Conv2d = layer
                enlarge_in = (i > 0)
                enlarge_out = (i < last_split_idx)

                # Determine how many output neurons this layer will add
                n_new_out = sp_layer.K if enlarge_out else 0
                # Input growth must match the *previous* splittable layer's
                # output growth, not this layer's own K.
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

        # Phase 1: optimize v parameters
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

        # Phase 2: score splits at different alpha values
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
