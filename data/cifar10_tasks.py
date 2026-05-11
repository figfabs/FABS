"""
Split CIFAR-10 into 5 tasks of 2 classes each.
Returns train/val/test DataLoaders per task.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_cifar10_transforms():
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    return train_transform, test_transform


def build_task_splits(n_tasks=config.N_TASKS,
                      n_classes_per_task=config.N_CLASSES_PER_TASK,
                      seed=config.DATA_SEED,
                      data_root='./data/cifar10',
                      batch_size=config.BATCH_SIZE,
                      val_samples=config.VAL_SAMPLES_PER_TASK):
    rng = np.random.RandomState(seed)
    all_classes = np.arange(n_tasks * n_classes_per_task)
    rng.shuffle(all_classes)
    task_classes = [all_classes[i*n_classes_per_task:(i+1)*n_classes_per_task].tolist()
                    for i in range(n_tasks)]

    train_transform, test_transform = get_cifar10_transforms()

    train_full = datasets.CIFAR10(root=data_root, train=True,
                                  download=True, transform=train_transform)
    test_full  = datasets.CIFAR10(root=data_root, train=False,
                                  download=True, transform=test_transform)

    train_targets = np.array(train_full.targets)
    test_targets  = np.array(test_full.targets)

    tasks = []
    for task_id, classes in enumerate(task_classes):
        class_set = set(classes)
        label_map = {orig: new for new, orig in enumerate(classes)}

        train_idx = np.where(np.isin(train_targets, list(class_set)))[0]
        test_idx  = np.where(np.isin(test_targets,  list(class_set)))[0]

        rng.shuffle(train_idx)
        val_idx   = train_idx[:val_samples]
        train_idx = train_idx[val_samples:]

        train_sub = _LabelRemapSubset(train_full, train_idx, label_map)
        # Val uses test_full's deterministic transform via a separate dataset instance
        val_dataset = datasets.CIFAR10(root=data_root, train=True,
                                       download=False, transform=test_transform)
        val_sub   = _LabelRemapSubset(val_dataset, val_idx,   label_map)
        test_sub  = _LabelRemapSubset(test_full,  test_idx,  label_map)

        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True)
        val_loader   = DataLoader(val_sub,   batch_size=batch_size, shuffle=False,
                                  num_workers=2, pin_memory=True)
        test_loader  = DataLoader(test_sub,  batch_size=batch_size, shuffle=False,
                                  num_workers=2, pin_memory=True)

        tasks.append({
            'task_id':       task_id,
            'classes':       classes,
            'train_loader':  train_loader,
            'val_loader':    val_loader,
            'test_loader':   test_loader,
            'train_dataset': train_sub,
        })

    return tasks


class _LabelRemapSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, label_map):
        self.dataset   = dataset
        self.indices   = indices
        self.label_map = label_map

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        return x, self.label_map[y]
