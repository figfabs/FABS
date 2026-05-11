import sys, os, multiprocessing
multiprocessing.set_start_method('fork', force=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from fabs.network import FABSNet

device = torch.device('cpu')

# Test construction
model = FABSNet(n_classes=2, device=device, dim_hidden=32, grow_ratio=0.35, granularity=3)
x = torch.randn(4, 3, 32, 32)
out = model(x)
assert out.shape == (4, 2), f"Expected (4, 2), got {out.shape}"

# Test penultimate features
feats = model.get_penultimate_features(x)
assert feats.dim() == 2 and feats.shape[0] == 4

# Test output growth
model.grow_output(2)
out2 = model(x)
assert out2.shape == (4, 4), f"Expected (4, 4), got {out2.shape}"

# Test layer weights extraction
weights = model.get_layer_weights()
assert len(weights) > 0

# Test spffn scoring (Firefly)
from torch.utils.data import TensorDataset
fake_ds = TensorDataset(torch.randn(32, 3, 32, 32), torch.randint(0, 2, (32,)))
model.spffn(fake_ds, n_batches=1)

# Test param count
n = model.get_num_params()
assert n > 0

print(f"PASS: FABSNet, params={n}, layers_to_split={model.layers_to_split}")
