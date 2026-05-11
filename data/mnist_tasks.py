"""
Permuted MNIST for fast continual learning iteration.

Each task applies a fixed random pixel permutation to 28x28 images.
All tasks share the same 10 classes — the challenge is learning
different input distributions, not different label sets.

Usage:
    tasks = build_permuted_mnist(n_tasks=5)
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_permuted_mnist(n_tasks=5, seed=config.DATA_SEED,
                         data_root='./data/mnist',
                         batch_size=config.BATCH_SIZE,
                         val_samples=200,
                         n_classes_per_task=10):
    """Build n_tasks permuted MNIST tasks. Each task permutes pixels differently."""
    rng = np.random.RandomState(seed)

    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_full = datasets.MNIST(root=data_root, train=True,
                                download=True, transform=base_transform)
    test_full = datasets.MNIST(root=data_root, train=False,
                               download=True, transform=base_transform)

    tasks = []
    for task_id in range(n_tasks):
        # Task 0 = identity permutation, rest are random
        if task_id == 0:
            perm = np.arange(28 * 28)
        else:
            perm = rng.permutation(28 * 28)

        # Split train into train/val
        n_train = len(train_full)
        indices = np.arange(n_train)
        rng.shuffle(indices)
        val_idx = indices[:val_samples]
        train_idx = indices[val_samples:]

        train_sub = _PermutedSubset(train_full, train_idx, perm)
        val_sub = _PermutedSubset(train_full, val_idx, perm)
        test_sub = _PermutedSubset(test_full, np.arange(len(test_full)), perm)

        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False,
                                num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_sub, batch_size=batch_size, shuffle=False,
                                 num_workers=2, pin_memory=True)

        tasks.append({
            'task_id': task_id,
            'classes': list(range(n_classes_per_task)),
            'train_loader': train_loader,
            'val_loader': val_loader,
            'test_loader': test_loader,
            'train_dataset': train_sub,
        })

    return tasks


class _PermutedSubset(Dataset):
    """Dataset that applies a pixel permutation to MNIST images."""

    def __init__(self, dataset, indices, permutation):
        self.dataset = dataset
        self.indices = indices
        self.permutation = torch.LongTensor(permutation)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        # x is [1, 28, 28], flatten → permute → reshape
        x_flat = x.view(-1)[self.permutation]
        x_perm = x_flat.view(1, 28, 28)
        # Pad to 32x32 and repeat to 3 channels (matches CIFAR-10 model input)
        x_pad = torch.nn.functional.pad(x_perm, (2, 2, 2, 2))  # [1, 32, 32]
        x_3ch = x_pad.repeat(3, 1, 1)  # [3, 32, 32]
        return x_3ch, y
