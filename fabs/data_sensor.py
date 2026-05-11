import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import List

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from scipy.linalg import sqrtm


class DataSensor:
    """
    AdaXpert-style data-drift sensor.

    Two mechanisms are provided:

    1. ``compute_wasserstein`` — Bures metric (2-Wasserstein between
       fitted Gaussians) to measure distribution shift between feature sets.

    2. ``needs_adaptation`` — Accuracy-gap heuristic that decides whether
       the model needs to adapt to a new task stream.
    """

    def __init__(self, device):
        self.device = device

    # ------------------------------------------------------------------
    # 2-Wasserstein (Bures metric)
    # ------------------------------------------------------------------

    def compute_wasserstein(self, feat_old: Tensor, feat_new: Tensor) -> float:
        """
        Bures metric between two empirical Gaussian distributions.

        Parameters
        ----------
        feat_old, feat_new : Tensor, shape [N, D]
            Feature matrices from the old and new data streams.

        Returns
        -------
        float
            W2 distance (not squared).

        Notes
        -----
        W2² = ||µ1 - µ2||² + Tr(S1 + S2 - 2·sqrt(S1 @ S2))

        ``scipy.linalg.sqrtm`` is used for the matrix square root.
        Numerical issues (imaginary components, negative eigenvalues) are
        handled by taking the real part and clipping near-zero negatives.
        """
        # Convert to numpy for covariance / sqrtm operations.
        X_old = feat_old.float().cpu().numpy()  # [N, D]
        X_new = feat_new.float().cpu().numpy()  # [M, D]

        mu1 = X_old.mean(axis=0)
        mu2 = X_new.mean(axis=0)

        # torch.cov / np.cov both expect [D, N] input.
        S1 = np.cov(X_old.T) if X_old.shape[0] > 1 else np.zeros((X_old.shape[1], X_old.shape[1]))
        S2 = np.cov(X_new.T) if X_new.shape[0] > 1 else np.zeros((X_new.shape[1], X_new.shape[1]))

        # Ensure 2-D arrays even for D == 1.
        S1 = np.atleast_2d(S1)
        S2 = np.atleast_2d(S2)

        # Mean term.
        diff_mu = mu1 - mu2
        mean_sq = float(diff_mu @ diff_mu)

        # Matrix square root of S1 @ S2.
        product = S1 @ S2
        sqrt_product: np.ndarray = np.array(sqrtm(product))

        # Handle numerical noise: take real part, clip tiny negatives.
        if np.iscomplexobj(sqrt_product):
            sqrt_product = np.real(sqrt_product)

        # Covariance term: Tr(S1 + S2 - 2 * sqrt(S1 S2))
        cov_term = float(np.trace(S1 + S2 - 2.0 * sqrt_product))
        # Clamp to avoid sqrt of negative values caused by numerical drift.
        cov_term = max(cov_term, 0.0)

        w2_sq = mean_sq + cov_term
        return float(np.sqrt(w2_sq))

    # ------------------------------------------------------------------
    # Adaptation gate
    # ------------------------------------------------------------------

    def needs_adaptation(
        self,
        model,
        old_loader: DataLoader,
        new_loader: DataLoader,
        old_task_id: int,
        new_task_id: int,
        n_classes_per_task: int,
        epsilon: float = 0.05,
    ) -> bool:
        """
        Return True when distribution shift (Wasserstein distance) exceeds epsilon.

        The previous accuracy-gap heuristic compared acc_old vs acc_new, but
        acc_new uses a randomly initialized head, making it meaningless.
        Instead, use the Wasserstein distance between feature distributions.
        """
        model.eval()
        feat_old = self.extract_features(model, old_loader, n_batches=2)
        feat_new = self.extract_features(model, new_loader, n_batches=2)
        model.train()

        w_dist = self.compute_wasserstein(feat_old, feat_new)
        return w_dist > epsilon

    def _eval_accuracy(self, model, loader: DataLoader, task_id: int,
                       n_classes_per_task: int, max_batches: int) -> float:
        correct = 0
        total = 0
        start = task_id * n_classes_per_task
        end = start + n_classes_per_task
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                x = x.to(self.device)
                y = y.to(self.device)
                logits = model(x)
                end_clamp = min(end, logits.shape[1])
                task_logits = logits[:, start:end_clamp]
                preds = task_logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        if total == 0:
            return 0.0
        return correct / total

    # ------------------------------------------------------------------
    # Feature extraction helper
    # ------------------------------------------------------------------

    def extract_features(
        self, model, loader: DataLoader, n_batches: int = 5
    ) -> Tensor:
        """
        Collect penultimate-layer features from up to *n_batches* batches.

        Returns
        -------
        Tensor, shape [N, D], on CPU.
        """
        feat_list: List[Tensor] = []
        model.eval()
        with torch.no_grad():
            for batch_idx, (x, *_) in enumerate(loader):
                if batch_idx >= n_batches:
                    break
                x = x.to(self.device)
                feats = model.get_penultimate_features(x)  # [B, D]
                feat_list.append(feats.cpu())
        model.train()

        return torch.cat(feat_list, dim=0)  # [N, D]
