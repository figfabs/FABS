"""
Split CIFAR-100 into N tasks of K classes each.
Returns train/val/test DataLoaders per task.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_cifar100_transforms():
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                             (0.2675, 0.2565, 0.2761)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                             (0.2675, 0.2565, 0.2761)),
    ])
    return train_transform, test_transform


def build_task_splits(n_tasks=config.N_TASKS,
                      n_classes_per_task=config.N_CLASSES_PER_TASK,
                      seed=config.DATA_SEED,
                      data_root='./data/cifar100',
                      batch_size=config.BATCH_SIZE,
                      val_samples=config.VAL_SAMPLES_PER_TASK):
    """
    Returns a list of dicts, one per task:
        {
            'task_id': int,
            'classes': List[int],           # original CIFAR-100 class indices
            'train_loader': DataLoader,
            'val_loader': DataLoader,       # 200 samples, for reward computation
            'test_loader': DataLoader,
            'train_dataset': Subset,        # full train subset (for Firefly spffn)
        }
    """
    rng = np.random.RandomState(seed)
    all_classes = np.arange(n_tasks * n_classes_per_task)
    rng.shuffle(all_classes)
    task_classes = [all_classes[i*n_classes_per_task:(i+1)*n_classes_per_task].tolist()
                    for i in range(n_tasks)]

    train_transform, test_transform = get_cifar100_transforms()

    train_full = datasets.CIFAR100(root=data_root, train=True,
                                   download=True, transform=train_transform)
    test_full  = datasets.CIFAR100(root=data_root, train=False,
                                   download=True, transform=test_transform)

    train_targets = np.array(train_full.targets)
    test_targets  = np.array(test_full.targets)

    tasks = []
    for task_id, classes in enumerate(task_classes):
        # Remap original class labels to 0..(K-1) for this task
        class_set = set(classes)
        label_map = {orig: new for new, orig in enumerate(classes)}

        # Build index lists
        train_idx = np.where(np.isin(train_targets, list(class_set)))[0]
        test_idx  = np.where(np.isin(test_targets,  list(class_set)))[0]

        # Shuffle and carve out val from train
        rng.shuffle(train_idx)
        val_idx   = train_idx[:val_samples]
        train_idx = train_idx[val_samples:]

        train_sub = _LabelRemapSubset(train_full, train_idx, label_map)
        val_sub   = _LabelRemapSubset(train_full, val_idx,   label_map)
        test_sub  = _LabelRemapSubset(test_full,  test_idx,  label_map)

        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True)
        val_loader   = DataLoader(val_sub,   batch_size=batch_size, shuffle=False,
                                  num_workers=2, pin_memory=True)
        test_loader  = DataLoader(test_sub,  batch_size=batch_size, shuffle=False,
                                  num_workers=2, pin_memory=True)

        tasks.append({
            'task_id':      task_id,
            'classes':      classes,
            'train_loader': train_loader,
            'val_loader':   val_loader,
            'test_loader':  test_loader,
            'train_dataset': train_sub,   # needed by Firefly spffn
        })

    return tasks


class _LabelRemapSubset(torch.utils.data.Dataset):
    """Wraps a Subset and remaps labels to 0..(K-1)."""
    def __init__(self, dataset, indices, label_map):
        self.dataset   = dataset
        self.indices   = indices
        self.label_map = label_map

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        return x, self.label_map[y]
