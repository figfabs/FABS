import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import time
import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:  # type: ignore
        def __init__(self, *a, **kw): pass
        def add_scalar(self, *a, **kw): pass
        def close(self): pass
from typing import List, Dict, Optional
from tqdm import tqdm
import config

from .network import FABSNet
from .network_resnet import FABSResNet18
from .network_mlp import FABSMlpNet
from .controller import FABSController
from .width_nas_controller import WidthNASController
from .knowledge_repo import KnowledgeRepo
from .data_sensor import DataSensor
from .continual_learner import ContinualLearner


class FABS:
    def __init__(
        self,
        device,
        n_tasks=config.N_TASKS,
        n_classes_per_task=config.N_CLASSES_PER_TASK,
        dim_hidden=config.DIM_HIDDEN,
        grow_ratio=config.GROW_RATIO,
        granularity=config.GRANULARITY,
        log_dir='runs/fabs',
        backbone='small_cnn',
    ):
        self.device = device
        self.n_tasks = n_tasks
        self.n_classes_per_task = n_classes_per_task
        self.dim_hidden = dim_hidden
        self.grow_ratio = grow_ratio
        self.granularity = granularity
        self.backbone = backbone
        self.writer = SummaryWriter(log_dir=log_dir)

        ctype = getattr(config, 'CONTROLLER_TYPE', 'rl')
        self.width_nas_widths = None  # populated by width_nas search at task 0

        # Build model. width_nas defers until task 0 train_loader available.
        if ctype == 'width_nas':
            self.model = None  # lazy
        elif backbone == 'resnet18':
            self.model = FABSResNet18(
                n_classes=n_classes_per_task,
                device=device,
                grow_ratio=grow_ratio,
                granularity=granularity,
            ).to(device)
        elif backbone == 'mlp':
            self.model = FABSMlpNet(
                n_classes=n_classes_per_task,
                device=device,
                grow_ratio=grow_ratio,
                granularity=granularity,
            ).to(device)
        else:
            self.model = FABSNet(
                n_classes=n_classes_per_task,
                device=device,
                dim_hidden=dim_hidden,
                grow_ratio=grow_ratio,
                granularity=granularity,
            ).to(device)

        if ctype == 'width_nas':
            # Width-NAS: arch picked once at task 0, then frozen RL skipped.
            # We still need a controller object for the learner; reuse FABSController
            # but it will be inert (no growth actions; learner does fine_tune_only).
            self.controller = FABSController().to(device)
            print(f'[FABS] WidthNAS(lock_at_task0={config.WIDTH_NAS_LOCK_AT_TASK0}, '
                  f'n_candidates={config.WIDTH_NAS_N_CANDIDATES}, '
                  f'top_k={config.WIDTH_NAS_TOP_K}, proxy={config.WIDTH_NAS_PROXY})')
        else:
            self.controller = FABSController().to(device)
            print(f'[FABS] FABSController(rl) lstm_h={config.LSTM_HIDDEN}, '
                  f'lr={config.CONTROLLER_LR}, ent={config.ENTROPY_COEFF}, '
                  f'beta={config.BETA}, gamma={config.GAMMA}')

        print(f'[FABS] hyperparams: dim_hidden={dim_hidden}, '
              f'grow_ratio={grow_ratio}, granularity={granularity}, '
              f'max_params={config.MAX_PARAMS}, '
              f'n_iters={config.N_ITERS_PER_TASK}x{config.EPOCHS_PER_ITER}ep, '
              f'lr={config.LR}, replay={config.REPLAY_SIZE}, '
              f'adapt_eps={config.ADAPT_EPSILON}')

        self.repo = KnowledgeRepo()
        self.sensor = DataSensor(device)
        # learner needs a model. For width_nas we build it lazily — defer learner.
        self.learner = None
        if self.model is not None:
            self.learner = ContinualLearner(self.model, self.controller, self.repo, device,
                                            writer=self.writer)

        self.task_results: List[Dict] = []   # per-task eval results
        self.prev_task_data: Optional[dict] = None

    def run(self, tasks: List[dict]) -> Dict:
        all_accs = []  # per-task accuracy after each task

        # Width-NAS: search task-0 arch, build FABSNet with chosen widths.
        ctype = getattr(config, 'CONTROLLER_TYPE', 'rl')
        if ctype == 'width_nas' and self.model is None:
            ctrl = WidthNASController(
                n_candidates=config.WIDTH_NAS_N_CANDIDATES,
                top_k=config.WIDTH_NAS_TOP_K,
                proxy=config.WIDTH_NAS_PROXY,
                choices=tuple(config.WIDTH_NAS_CHOICES),
                n_layers_choices=(config.WIDTH_NAS_N_LAYERS,),
                score_batch_size=64,
                n_classes=self.n_classes_per_task,
                input_hw=32,
                in_channels=3,
                device=str(self.device),
                seed=config.DATA_SEED,
                verbose=config.WIDTH_NAS_VERBOSE,
            )
            top = ctrl.search(tasks[0]['train_loader'])
            assert len(top) > 0, 'width_nas search returned no candidates'
            chosen = top[0]['widths']
            self.width_nas_widths = chosen
            print(f'[FABS] width_nas chose widths={chosen} '
                  f'score={top[0]["score"]:.4g} params={top[0]["n_params"]:,}')
            self.model = FABSNet(
                n_classes=self.n_classes_per_task,
                device=self.device,
                dim_hidden=self.dim_hidden,
                grow_ratio=self.grow_ratio,
                granularity=self.granularity,
                widths=chosen,
            ).to(self.device)
            self.learner = ContinualLearner(self.model, self.controller, self.repo,
                                            self.device, writer=self.writer)

        task_pbar = tqdm(enumerate(tasks), total=len(tasks), desc='FABS Tasks', unit='task')
        for task_id, task_data in task_pbar:
            task_pbar.set_description(f'FABS Task {task_id+1}/{len(tasks)} classes={task_data["classes"]}')
            task_start_time = time.time()

            # Grow output head for new classes (tasks > 0)
            if task_id > 0:
                self.model.grow_output(self.n_classes_per_task)

            # Compute state for controller
            if task_id == 0:
                # First task: no previous data, just fine-tune
                self.learner.fine_tune_only(task_id, task_data)
                w_dist = 0.0
                similarities = []
                state_vec = torch.zeros(config.MAX_TASKS + 1, device=self.device)
            else:
                # prev_task_data is guaranteed non-None when task_id > 0
                prev_data: dict = self.prev_task_data  # type: ignore[assignment]

                # Extract features from old and new data
                feat_old = self.sensor.extract_features(
                    self.model, prev_data['val_loader'], n_batches=5
                )
                feat_new = self.sensor.extract_features(
                    self.model, task_data['val_loader'], n_batches=5
                )
                w_dist = self.sensor.compute_wasserstein(feat_old, feat_new)

                # Compute similarities to all prior tasks
                new_embedding = feat_new.mean(dim=0)
                similarities = self.repo.compute_similarity(task_id, new_embedding.to(self.device))

                # Build state vector: [sim_0, ..., sim_{t-1}, 0, ..., 0, w_dist]
                state_vec = torch.zeros(config.MAX_TASKS + 1, device=self.device)
                for i, s in enumerate(similarities):
                    if i < config.MAX_TASKS:
                        state_vec[i] = float(s)
                state_vec[-1] = float(w_dist)

                # Width-NAS: arch is locked, no growth ever — fine-tune only.
                if ctype == 'width_nas':
                    print(f'  [WidthNAS] locked arch, fine-tuning only')
                    self.learner.fine_tune_only(task_id, task_data)
                # Gate: run full architecture search or just fine-tune
                elif self.sensor.needs_adaptation(
                    self.model,
                    prev_data['val_loader'],
                    task_data['val_loader'],
                    old_task_id=task_id - 1,
                    new_task_id=task_id,
                    n_classes_per_task=self.n_classes_per_task,
                    epsilon=config.ADAPT_EPSILON,
                ):
                    print(f'  [Sensor] adaptation needed (W2={w_dist:.4f})')
                    self.learner.learn_task(task_id, task_data, state_vec, similarities)
                else:
                    print(f'  [Sensor] no adaptation needed, fine-tuning only')
                    self.learner.fine_tune_only(task_id, task_data)

            # Freeze non-split channels only when the task actually grew something.
            # Empty split_info previously froze EVERY channel of splittable layers
            # (see network.freeze_non_split_channels else-branch), which caused
            # catastrophic forgetting after task 2.
            split_info = getattr(self.learner, 'last_split_info', None)
            if split_info:
                self.model.freeze_non_split_channels(split_info)
                self.learner.last_split_info = None  # consume; don't carry stale

            # Save task state
            self.repo.save_task(task_id, self.model, task_data['val_loader'],
                               train_loader=task_data['train_loader'])
            self.prev_task_data = task_data

            # Evaluate on all tasks seen so far
            task_accs = self._evaluate_all(tasks[:task_id + 1])
            avg_acc = sum(task_accs) / len(task_accs)
            all_accs.append(avg_acc)

            print(f'  [Eval] task accs: {[f"{a:.3f}" for a in task_accs]}')
            print(f'  [Eval] avg acc: {avg_acc:.3f}')
            print(f'  [Model] params: {self.model.get_num_params():,}')

            n_params = self.model.get_num_params()
            task_elapsed = time.time() - task_start_time
            print(f'  [Time] task {task_id}: {task_elapsed:.1f}s')

            self.task_results.append({
                'task_id': task_id,
                'classes': task_data['classes'],
                'task_accs': task_accs,
                'avg_acc': avg_acc,
                'n_params': n_params,
                'w_dist': float(w_dist) if task_id > 0 else 0.0,
                'train_time': task_elapsed,
            })

            # TensorBoard per-task summary
            self.writer.add_scalar('eval/avg_accuracy', avg_acc, task_id)
            self.writer.add_scalar('eval/params', n_params, task_id)
            self.writer.add_scalar('eval/task_time', task_elapsed, task_id)
            for i, a in enumerate(task_accs):
                self.writer.add_scalar(f'eval/task{i}_acc', a, task_id)

            task_pbar.set_postfix(avg_acc=f'{avg_acc:.3f}', params=n_params)

        task_pbar.close()
        final_avg = sum(all_accs) / len(all_accs)
        print(f'\n=== Final Average Incremental Accuracy: {final_avg:.4f} ===')

        # Save model, controller, and repo state
        os.makedirs('results', exist_ok=True)
        save_path = 'results/fabs_checkpoint.pt'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'controller_state_dict': self.controller.state_dict(),
            'final_avg_acc': final_avg,
            'n_tasks_trained': len(tasks),
        }, save_path)
        print(f'Checkpoint saved to {save_path}')

        self.writer.close()
        return {
            'task_results': self.task_results,
            'final_avg_acc': final_avg,
            'all_accs': all_accs,
        }

    def _evaluate_all(self, tasks: List[dict]) -> List[float]:
        accs = []
        self.model.eval()
        with torch.no_grad():
            for task_data in tasks:
                correct = total = 0
                task_id = task_data['task_id']
                K = self.n_classes_per_task
                start = task_id * K
                end = start + K
                # Restore task-specific BN stats for evaluation
                self.repo.load_bn_stats(task_id, self.model)
                for x, y in task_data['test_loader']:
                    x, y = x.to(self.device), y.to(self.device)
                    logits = self.model(x)
                    # clip to available output neurons
                    end_clamp = min(end, logits.shape[1])
                    if start >= logits.shape[1]:
                        break
                    task_logits = logits[:, start:end_clamp]
                    preds = task_logits.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)
                accs.append(correct / max(total, 1))
        self.model.train()
        return accs

    def _evaluate_all_dual(self, tasks: List[dict]):
        """Dual Task-IL + Class-IL eval. Returns (task_il_accs, class_il_accs)."""
        task_il_accs, class_il_accs = [], []
        self.model.eval()
        K = self.n_classes_per_task
        with torch.no_grad():
            for task_data in tasks:
                task_id = task_data['task_id']
                start = task_id * K
                end = start + K
                self.repo.load_bn_stats(task_id, self.model)
                ti_correct = ci_correct = total = 0
                for x, y in task_data['test_loader']:
                    x, y = x.to(self.device), y.to(self.device)
                    logits = self.model(x)
                    if start >= logits.shape[1]:
                        break
                    end_clamp = min(end, logits.shape[1])
                    # Task-IL: mask to task slice
                    ti_preds = logits[:, start:end_clamp].argmax(dim=1)
                    ti_correct += (ti_preds == y).sum().item()
                    # Class-IL: argmax over all logits, compare to offset label
                    ci_preds = logits.argmax(dim=1)
                    ci_correct += (ci_preds == (y + start)).sum().item()
                    total += y.size(0)
                task_il_accs.append(ti_correct / max(total, 1))
                class_il_accs.append(ci_correct / max(total, 1))
        self.model.train()
        return task_il_accs, class_il_accs
