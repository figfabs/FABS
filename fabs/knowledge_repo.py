import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader


class KnowledgeRepo:
    """
    BNS-style per-task knowledge repository.

    Stores model weights, validation data loaders, mean penultimate-layer
    feature embeddings, BN statistics, and replay buffers for each encountered
    task.  Provides similarity scoring so the FABS controller can identify
    which previously seen tasks are most related to an incoming task.
    """

    def __init__(self):
        self.weights: Dict[int, Dict[int, Tensor]] = {}
        self.val_data: Dict[int, DataLoader] = {}
        self.embeddings: Dict[int, Tensor] = {}
        self.bn_stats: Dict[int, List[Dict[str, Tensor]]] = {}
        self.replay_buffers: Dict[int, Dict[str, Tensor]] = {}  # {task_id: {features, labels}}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_task(self, task_id: int, model, val_loader: DataLoader,
                  train_loader: DataLoader = None,
                  n_replay_samples: int = None) -> None:
        """
        Snapshot a trained model and its validation loader for *task_id*.

        Steps
        -----
        1. Cache layer weights returned by ``model.get_layer_weights()``.
        2. Store the raw validation DataLoader.
        3. Run ``model.get_penultimate_features`` over the validation set
           (no_grad) and record the mean embedding.
        4. Save BN running statistics for task-specific normalization.
        5. Store a replay buffer of penultimate features for latent replay.
        """
        # 1. Layer weights
        self.weights[task_id] = model.get_layer_weights()

        # 2. Validation loader
        self.val_data[task_id] = val_loader

        # 3. Mean penultimate embedding
        feat_list: List[Tensor] = []
        img_list: List[Tensor] = []
        label_list: List[Tensor] = []
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                x, y = batch[0], batch[1]
                x = x.to(next(model.parameters()).device)
                feats = model.get_penultimate_features(x)  # [B, D]
                feat_list.append(feats.cpu())
                img_list.append(x.cpu())
                label_list.append(y.cpu())
        model.train()

        all_feats = torch.cat(feat_list, dim=0)          # [N, D]
        all_images = torch.cat(img_list, dim=0)           # [N, C, H, W]
        all_labels = torch.cat(label_list, dim=0)         # [N]
        self.embeddings[task_id] = all_feats.mean(dim=0)  # [D]

        # 4. Save BN statistics
        self.save_bn_stats(task_id, model)

        # 5. Replay buffer: sample from train data (not val) to avoid contaminating eval
        if n_replay_samples is None:
            try:
                import config as _cfg
                n_replay_samples = int(getattr(_cfg, 'REPLAY_SIZE', 500))
            except Exception:
                n_replay_samples = 500
        replay_loader = train_loader if train_loader is not None else val_loader
        replay_imgs: List[Tensor] = []
        replay_lbls: List[Tensor] = []
        collected = 0
        for batch in replay_loader:
            rx, ry = batch[0], batch[1]
            replay_imgs.append(rx)
            replay_lbls.append(ry)
            collected += rx.shape[0]
            if collected >= n_replay_samples:
                break
        all_replay_imgs = torch.cat(replay_imgs, dim=0)
        all_replay_lbls = torch.cat(replay_lbls, dim=0)
        n = min(n_replay_samples, all_replay_imgs.shape[0])
        perm = torch.randperm(all_replay_imgs.shape[0])[:n]
        sel_imgs = all_replay_imgs[perm]
        sel_lbls = all_replay_lbls[perm]

        # DER++ soft-logit snapshot: forward selected images through the just-
        # trained model and store output logits for distillation on next tasks.
        # Stored fp32 on CPU. Cost: n_replay × n_classes_so_far × 4 bytes.
        soft_logits: Tensor
        try:
            dev = next(model.parameters()).device
            model.eval()
            chunks: List[Tensor] = []
            with torch.no_grad():
                bs = 64
                for i in range(0, sel_imgs.shape[0], bs):
                    chunk = sel_imgs[i:i+bs].to(dev)
                    chunks.append(model(chunk).detach().cpu())
            model.train()
            soft_logits = torch.cat(chunks, dim=0)  # [n, n_classes_current]
        except Exception:
            # Fallback: empty placeholder; learner must handle missing logits
            soft_logits = torch.zeros(n, 0)

        self.replay_buffers[task_id] = {
            'images': sel_imgs,                 # [n, C, H, W]
            'labels': sel_lbls,                 # [n]
            'soft_logits': soft_logits,         # [n, K_at_save_time]
        }

    # ------------------------------------------------------------------
    # Similarity
    # ------------------------------------------------------------------

    def compute_similarity(self, task_id: int, new_embedding: Tensor) -> List[float]:
        """
        Return similarity scores between *new_embedding* and the stored
        embeddings for tasks 0 … task_id-1.

        Three BNS metrics are combined:

        * Cosine similarity              (range ~[-1, 1])
        * exp(-L2)                       (range (0, 1])
        * exp(-KL)                       (range (0, 1])

        Combined score = cosine + exp(-l2) + exp(-kl)  (higher ⇒ more similar)

        Returns an empty list when task_id == 0.
        """
        if task_id == 0:
            return []

        e1 = new_embedding.float().cpu()
        e1_orig = e1
        scores: List[float] = []

        for prev_id in range(task_id):
            e1 = e1_orig.clone()
            if prev_id not in self.embeddings:
                scores.append(0.0)
                continue

            e2 = self.embeddings[prev_id].float().cpu()

            # Truncate to shared dimensions (padding biases L2/KL toward older tasks)
            if e1.shape[0] != e2.shape[0]:
                min_dim = min(e1.shape[0], e2.shape[0])
                e1 = e1[:min_dim]
                e2 = e2[:min_dim]

            # --- Cosine similarity -------------------------------------------
            cosine = F.cosine_similarity(
                e1.unsqueeze(0), e2.unsqueeze(0)
            ).item()

            # --- Negative L2 (converted to non-negative via exp) -------------
            l2 = torch.norm(e1 - e2).item()
            exp_neg_l2 = math.exp(-l2)

            # --- KL divergence -----------------------------------------------
            # Treat embeddings as unnormalized log-probs; convert to proper
            # distributions via softmax before computing KL.
            p = F.softmax(e1, dim=0)   # reference distribution
            q = F.softmax(e2, dim=0)   # approximation distribution
            log_q = torch.log(q + 1e-10)
            kl = F.kl_div(log_q, p, reduction='sum').item()  # KL(p || q)
            # KL can be slightly negative due to floating-point; clip to 0.
            kl = max(kl, 0.0)
            exp_neg_kl = math.exp(-kl)

            score = cosine + exp_neg_l2 + exp_neg_kl
            scores.append(score)

        return scores

    # ------------------------------------------------------------------
    # Weight retrieval
    # ------------------------------------------------------------------

    def get_weights(self, task_id: int, layer_idx: int) -> Optional[Tensor]:
        """Return the stored weight tensor for (task_id, layer_idx), or None."""
        task_weights = self.weights.get(task_id)
        if task_weights is None:
            return None
        return task_weights.get(layer_idx)

    def get_fused_weights(
        self, layer_idx: int, task_ids: List[int]
    ) -> Optional[Tensor]:
        """
        Average weights across *task_ids* for *layer_idx*.

        Uses the largest shape (from the most recent task after splits) as the
        reference. Smaller tensors are zero-padded to match before averaging.
        Returns None when no valid weights are found.
        """
        raw: List[Tensor] = []

        for tid in task_ids:
            w = self.get_weights(tid, layer_idx)
            if w is None:
                continue
            raw.append(w.float())

        if not raw:
            return None

        # Find the maximum size along each dimension across all stored weights.
        max_shape = list(raw[0].shape)
        for w in raw[1:]:
            for d in range(len(max_shape)):
                max_shape[d] = max(max_shape[d], w.shape[d])
        max_shape = torch.Size(max_shape)

        # Pad each tensor with zeros to match max_shape, then average.
        padded: List[Tensor] = []
        for w in raw:
            if w.shape == max_shape:
                padded.append(w)
            else:
                pad_sizes: List[int] = []
                # F.pad expects sizes in reverse dimension order, pairs of (before, after)
                for d in reversed(range(len(max_shape))):
                    pad_sizes.extend([0, max_shape[d] - w.shape[d]])
                padded.append(F.pad(w, pad_sizes))

        stacked = torch.stack(padded, dim=0)   # [K, ...]
        return stacked.mean(dim=0)

    # ------------------------------------------------------------------
    # BatchNorm statistics
    # ------------------------------------------------------------------

    def save_bn_stats(self, task_id: int, model) -> None:
        """Save BN running_mean and running_var for all BN layers."""
        stats: List[Dict[str, Tensor]] = []
        for module in model.modules():
            if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                stats.append({
                    'running_mean': module.running_mean.cpu().clone(),
                    'running_var': module.running_var.cpu().clone(),
                })
        self.bn_stats[task_id] = stats

    def load_bn_stats(self, task_id: int, model) -> None:
        """Restore BN running_mean and running_var for a specific task."""
        if task_id not in self.bn_stats:
            return
        stats = self.bn_stats[task_id]
        bn_modules = [m for m in model.modules()
                      if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d))]
        for i, module in enumerate(bn_modules):
            if i < len(stats):
                rm = stats[i]['running_mean']
                rv = stats[i]['running_var']
                # Handle dimension growth from Firefly splits
                if module.running_mean.shape[0] >= rm.shape[0]:
                    module.running_mean[:rm.shape[0]] = rm.to(module.running_mean.device)
                    module.running_var[:rm.shape[0]] = rv.to(module.running_var.device)
                    # Zero-init new BN channels that didn't exist for this task
                    if module.running_mean.shape[0] > rm.shape[0]:
                        module.running_mean[rm.shape[0]:] = 0.0
                        module.running_var[rm.shape[0]:] = 1.0
            else:
                # New BN layer added by Firefly split — reset to default
                module.running_mean.zero_()
                module.running_var.fill_(1.0)

    # ------------------------------------------------------------------
    # Replay buffer retrieval
    # ------------------------------------------------------------------

    def get_replay_batch(self, exclude_task: int) -> Optional[Dict[str, Tensor]]:
        """Get a combined replay batch of raw images from all tasks except exclude_task."""
        imgs_list: List[Tensor] = []
        labels_list: List[Tensor] = []
        for tid, buf in self.replay_buffers.items():
            if tid == exclude_task:
                continue
            imgs_list.append(buf['images'])
            labels_list.append(buf['labels'])
        if not imgs_list:
            return None
        return {
            'images': torch.cat(imgs_list, dim=0),
            'labels': torch.cat(labels_list, dim=0),
        }
