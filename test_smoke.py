"""Smoke test: FABS + baselines import and construct without error."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

# Test FABS construction
from fabs import FABS
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
fabs = FABS(device=device, n_tasks=5, n_classes_per_task=2, dim_hidden=32)
print(f"FABS constructed: params={fabs.model.get_num_params()}")

# Test baseline model construction
from baselines import build_baseline_model
model = build_baseline_model(n_classes=2, device=device)
x = torch.randn(4, 3, 32, 32)
out = model(x)
assert out.shape == (4, 2), f"Baseline model output shape wrong: {out.shape}"
print(f"Baseline model OK: {out.shape}")

print("PASS: smoke test")
