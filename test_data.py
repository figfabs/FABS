import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing
from data.cifar10_tasks import build_task_splits

def main():
    tasks = build_task_splits(n_tasks=5, data_root='./data/cifar10')
    assert len(tasks) == 5

    for t in tasks:
        assert 'train_loader' in t
        assert 'val_loader' in t
        assert 'test_loader' in t
        assert 'train_dataset' in t
        assert len(t['classes']) == 2
        x, y = next(iter(t['train_loader']))
        assert x.shape[1:] == (3, 32, 32)
        assert y.max().item() <= 1
        assert y.min().item() >= 0

    all_classes = []
    for t in tasks:
        all_classes.extend(t['classes'])
    assert sorted(all_classes) == list(range(10))
    print("PASS: cifar10_tasks")

if __name__ == '__main__':
    multiprocessing.set_start_method('fork')
    main()
