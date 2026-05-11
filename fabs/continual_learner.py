import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from torch.utils.data import DataLoader
from typing import List, Dict
from tqdm import tqdm
import config

# relative imports within fabs/
from .controller import FABSController, ACTION_NAMES
from .knowledge_repo import KnowledgeRepo


class ContinualLearner:
    def __init__(
        self,
        model,
        controller: FABSController,
        repo: KnowledgeRepo,
        device,
        n_iters=config.N_ITERS_PER_TASK,
        epochs_per_iter=config.EPOCHS_PER_ITER,
        lr=config.LR,
        l2_eta=config.L2_TRANSFER_ETA,
        n_batches_split=config.N_BATCHES_SPLIT,
        writer=None,
    ):
        self.model = model
        self.controller = controller
        self.repo = repo
        self.device = device
        self.n_iters = n_iters
        self.epochs_per_iter = epochs_per_iter
        self.lr = lr
        self.l2_eta = l2_eta
        self.n_batches_split = n_batches_split
        self.writer = writer  # TensorBoard SummaryWriter
        self.last_split_info = None  # populated by learn_task after splits

    def _bn_modules(self):
        return [m for m in self.model.modules()
                if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d))]

    def _snapshot_bn_running(self):
        return [(m.running_mean.detach().clone(), m.running_var.detach().clone())
                for m in self._bn_modules()]

    def _restore_bn_running(self, snap):
        for m, (rm, rv) in zip(self._bn_modules(), snap):
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)

    def apply_actions(self, actions: List[int], task_id: int, similarities: List[float]):
        for layer_pos, action_idx in enumerate(actions):
            if layer_pos >= len(self.model.layers_to_split):
                break
            layer_idx = self.model.layers_to_split[layer_pos]
            action_name = ACTION_NAMES[action_idx]

            if action_name in ('reuse', 'mask'):
                if task_id > 0 and len(similarities) > 0:
                    best_task = int(torch.tensor(similarities).argmax().item())
                    w = self.repo.get_weights(best_task, layer_idx)
                    if w is not None:
                        self.model.load_layer_weights(layer_idx, w.to(self.device), action_name)
            elif action_name == 'fuse':
                prev_task_ids = list(range(task_id))
                if prev_task_ids:
                    w = self.repo.get_fused_weights(layer_idx, prev_task_ids)
                    if w is not None:
                        self.model.load_layer_weights(layer_idx, w.to(self.device), 'fuse')

    def _train_epoch(
        self,
        train_loader: DataLoader,
        transfer_layers: List[int],
        reference_weights: Dict[int, torch.Tensor],
        task_id: int = 0,
    ) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        K = config.N_CLASSES_PER_TASK
        start = task_id * K
        end = start + K
        criterion = self.model.criterion

        # Get replay batch from previous tasks (raw image replay)
        replay_batch = self.repo.get_replay_batch(exclude_task=task_id) if task_id > 0 else None

        for x, y in train_loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model.forward(x)
            end_clamp = min(end, logits.shape[1])
            task_logits = logits[:, start:end_clamp]
            loss = criterion(task_logits, y)

            # L2 transfer regularization folded into task loss
            for layer_idx in transfer_layers:
                ref_w = reference_weights.get(layer_idx)
                if ref_w is not None:
                    layer = self.model.net[layer_idx]
                    curr_w = layer.module.weight  # type: ignore[union-attr]
                    slices = tuple(slice(0, min(c, r)) for c, r in zip(curr_w.shape, ref_w.shape))
                    loss = loss + self.l2_eta * ((curr_w[slices] - ref_w[slices].to(self.device)) ** 2).sum()

            # Raw image replay with BN-stat restoration + gradient balancing.
            # Two-phase backward so BN stat swaps don't collide with autograd's
            # saved-tensor version checks from the main loss forward.
            self.model.optimizer.zero_grad()
            # Phase 1: task loss → .grad
            loss.backward(retain_graph=False)
            task_norm = sum(p.grad.norm().item() for p in self.model.parameters()
                            if p.grad is not None)
            task_grad_snap = [p.grad.detach().clone() if p.grad is not None else None
                              for p in self.model.parameters()]
            self.model.optimizer.zero_grad()

            if replay_batch is not None and task_id > 0:
                cur_bn = self._snapshot_bn_running()
                was_training = self.model.training
                self.model.eval()  # freeze BN running-stat updates during replay
                # DER++ (Buzzega 2020 NeurIPS, reference impl
                # references/mammoth/models/derpp.py):
                #   loss = beta * CE(replay_logits, replay_y)
                #          + alpha * MSE(replay_logits, stored_soft_logits)
                # alpha=0, beta=1 reproduces FABS master replay (CE only).
                derpp_alpha = float(getattr(config, 'DERPP_ALPHA', 0.0))
                derpp_beta = float(getattr(config, 'DERPP_BETA', 1.0))
                for tid, buf in self.repo.replay_buffers.items():
                    if tid == task_id:
                        continue
                    self.repo.load_bn_stats(tid, self.model)
                    r_imgs = buf['images'].to(self.device)
                    r_lbls = buf['labels'].to(self.device)
                    r_logits = self.model.forward(r_imgs)
                    t_start = tid * K
                    t_end_clamp = min(t_start + K, r_logits.shape[1])
                    if t_start < r_logits.shape[1]:
                        r_loss = derpp_beta * criterion(
                            r_logits[:, t_start:t_end_clamp], r_lbls
                        )
                        # MSE on stored full-output logits (slice to common width
                        # if head grew since save).
                        soft = buf.get('soft_logits', None)
                        if (derpp_alpha > 0.0 and soft is not None
                                and isinstance(soft, torch.Tensor)
                                and soft.numel() > 0):
                            soft_dev = soft.to(self.device)
                            stored_K = soft_dev.shape[1]
                            cur_K = r_logits.shape[1]
                            slice_K = min(stored_K, cur_K)
                            if slice_K > 0:
                                mse = ((r_logits[:, :slice_K]
                                        - soft_dev[:, :slice_K]) ** 2).mean()
                                r_loss = r_loss + derpp_alpha * mse
                        r_loss.backward()
                if was_training:
                    self.model.train()
                self._restore_bn_running(cur_bn)

                # Note: grad-balancing uses sum-of-per-task grads. Mean-normalizing
                # first (1/K * replay_grad) would be cancelled by balance_coeff
                # scaling K-fold — algebraically identical update. Skipping.
                replay_norm = sum(p.grad.norm().item() for p in self.model.parameters()
                                  if p.grad is not None)
                balance_coeff = (task_norm / replay_norm) if replay_norm > 1e-8 else 1.0
                # Fuse: final_grad = task_grad + balance_coeff * replay_grad
                for p, tg in zip(self.model.parameters(), task_grad_snap):
                    rg = p.grad
                    if tg is None and rg is None:
                        continue
                    new = (tg if tg is not None else 0) + balance_coeff * (rg if rg is not None else 0)
                    if isinstance(new, torch.Tensor):
                        p.grad = new
                    else:
                        p.grad = None
            else:
                # No replay — restore task grads
                for p, tg in zip(self.model.parameters(), task_grad_snap):
                    p.grad = tg

            self.model.zero_frozen_grads()
            self.model.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

    def _eval_accuracy(self, loader: DataLoader, task_id: int,
                       n_classes_per_task: int = config.N_CLASSES_PER_TASK,
                       max_batches: int = 10) -> float:
        self.model.eval()
        correct = total = 0
        start = task_id * n_classes_per_task
        end = start + n_classes_per_task
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                if i >= max_batches:
                    break
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model.forward(x)
                end_clamp = min(end, logits.shape[1])
                task_logits = logits[:, start:end_clamp]
                preds = task_logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        self.model.train()
        return correct / max(total, 1)

    def eval_class_il(self, loader: DataLoader, task_id: int,
                      n_classes_per_task: int = config.N_CLASSES_PER_TASK,
                      max_batches: int = 10) -> float:
        """Class-IL: argmax over ALL logits (no task mask). Labels offset by task_id*K."""
        self.model.eval()
        correct = total = 0
        offset = task_id * n_classes_per_task
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                if i >= max_batches:
                    break
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model.forward(x)
                preds = logits.argmax(dim=1)
                correct += (preds == (y + offset)).sum().item()
                total += y.size(0)
        self.model.train()
        return correct / max(total, 1)

    def learn_task(
        self,
        task_id: int,
        task_data: dict,
        state_vec: torch.Tensor,
        similarities: List[float],
    ):
        train_loader = task_data['train_loader']
        val_loader   = task_data['val_loader']
        train_dataset = task_data['train_dataset']

        # --- Phase 0: Sample actions ONCE, apply weights ONCE, split ONCE ---
        # Bug fix: previously these happened every iteration, destroying
        # trained weights and splitting 5x per task.
        self.controller.train()
        actions, log_prob, entropy = self.controller.forward(
            state_vec, len(self.model.layers_to_split)
        )

        transfer_layers = []
        grow_layers = []
        reference_weights: Dict[int, torch.Tensor] = {}

        for layer_pos, action_idx in enumerate(actions):
            if layer_pos >= len(self.model.layers_to_split):
                break
            layer_idx = self.model.layers_to_split[layer_pos]
            action_name = ACTION_NAMES[action_idx]
            if action_name in ('reuse', 'fuse', 'mask'):
                transfer_layers.append(layer_idx)
                if action_name in ('reuse', 'mask') and task_id > 0 and len(similarities) > 0:
                    best_task = int(torch.tensor(similarities).argmax().item())
                    w = self.repo.get_weights(best_task, layer_idx)
                    if w is not None:
                        reference_weights[layer_idx] = w
                elif action_name == 'fuse' and task_id > 0:
                    w = self.repo.get_fused_weights(layer_idx, list(range(task_id)))
                    if w is not None:
                        reference_weights[layer_idx] = w
            elif action_name in ('adapt', 'new'):
                grow_layers.append(layer_idx)

        # Apply weight transfer actions once
        self.apply_actions(actions, task_id, similarities)

        # Split once, freeze immediately after
        params_before = self.model.get_num_params()
        if grow_layers and params_before < config.MAX_PARAMS:
            split_info = self.model.split('fireflyn', train_dataset, self.n_batches_split)
            self.last_split_info = split_info
            self.model.create_optimizer()
            # Freeze non-split channels immediately so training respects them
            self.model.freeze_non_split_channels(split_info)
        params_after = self.model.get_num_params()

        action_str = ''.join([ACTION_NAMES[a][0] for a in actions])

        # --- Training iterations (model params only, no more action/split changes) ---
        pbar = tqdm(range(self.n_iters), desc=f'Task {task_id} learn',
                    leave=False, unit='iter')
        for iteration in pbar:
            prev_curr_acc = self._eval_accuracy(val_loader, task_id) if iteration > 0 else 0.0
            acc_before = self._eval_prev_tasks_accuracy(task_id) if task_id > 0 else 0.0
            for _ in range(self.epochs_per_iter):
                loss = self._train_epoch(train_loader, transfer_layers, reference_weights, task_id=task_id)
            curr_acc = self._eval_accuracy(val_loader, task_id)
            acc_after = self._eval_prev_tasks_accuracy(task_id) if task_id > 0 else curr_acc

            pbar.set_postfix(acc=f'{acc_after:.3f}',
                             loss=f'{loss:.3f}', actions=action_str)

            # TensorBoard logging
            if self.writer is not None:
                global_step = task_id * self.n_iters + iteration
                self.writer.add_scalar(f'task{task_id}/accuracy', acc_after, iteration)
                self.writer.add_scalar(f'task{task_id}/reward', 0.0, iteration)
                self.writer.add_scalar(f'task{task_id}/loss', loss, iteration)
                self.writer.add_scalar(f'task{task_id}/params', params_after, iteration)
                self.writer.add_scalar('global/accuracy', acc_after, global_step)
                self.writer.add_scalar('global/reward', 0.0, global_step)
                self.writer.add_scalar('global/params', params_after, global_step)

        pbar.close()

        # --- Update controller ONCE with final reward ---
        acc_before_final = self._eval_prev_tasks_accuracy(task_id) if task_id > 0 else 0.0
        acc_after_final = self._eval_prev_tasks_accuracy(task_id) if task_id > 0 else curr_acc
        reward = self.controller.compute_reward(
            acc_before_final, acc_after_final, params_before, params_after,
            curr_acc=curr_acc, prev_curr_acc=0.0,
        )
        self.controller.update(log_prob, entropy, reward)

    def _eval_prev_tasks_accuracy(self, task_id: int) -> float:
        if task_id == 0:
            return 0.0
        accs = []
        for t in range(task_id):
            val_data = self.repo.val_data.get(t)
            if val_data is not None:
                accs.append(self._eval_accuracy(val_data, t, max_batches=3))
        return sum(accs) / max(len(accs), 1)

    def fine_tune_only(self, task_id: int, task_data: dict):
        train_loader = task_data['train_loader']
        val_loader   = task_data['val_loader']
        total_epochs = self.n_iters * self.epochs_per_iter
        pbar = tqdm(range(total_epochs), desc=f'Task {task_id} finetune',
                    leave=False, unit='ep')
        for epoch in pbar:
            loss = self._train_epoch(train_loader, [], {}, task_id=task_id)
            if (epoch + 1) % 5 == 0 or epoch == total_epochs - 1:
                acc = self._eval_accuracy(val_loader, task_id)
                pbar.set_postfix(loss=f'{loss:.3f}', acc=f'{acc:.3f}')
                if self.writer is not None:
                    self.writer.add_scalar(f'task{task_id}/finetune_loss', loss, epoch)
                    self.writer.add_scalar(f'task{task_id}/finetune_acc', acc, epoch)
        pbar.close()
        acc = self._eval_accuracy(val_loader, task_id)
        print(f'  [Task {task_id}] fine-tune acc={acc:.3f}')
