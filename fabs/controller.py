"""
FABSController: LSTM-based RL agent (BNS architecture, AdaXpert-conditioned state).

Actions per layer (5, same as BNS):
    0 reuse  — copy weights from most similar previous task
    1 fuse   — average weights across all previous tasks
    2 mask   — freeze layer via sigmoid mask
    3 adapt  — Firefly fireflyn split (grow existing neurons)
    4 new    — Firefly spffn_add_new (add brand new neurons)

State vector S_t = [task_similarities (max_tasks dims), w_distance (1 dim)]
"""
import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from typing import List, Tuple

import config

ACTION_NAMES: List[str] = ['reuse', 'fuse', 'mask', 'adapt', 'new']
N_ACTIONS = len(ACTION_NAMES)


class FABSController(nn.Module):
    """
    Auto-regressive LSTM controller. At each step it reads the global state
    vector concatenated with the previous action embedding and emits an action
    logit for that layer.
    """

    def __init__(
        self,
        max_tasks: int = config.MAX_TASKS,
        action_embed_dim: int = config.ACTION_EMBED_DIM,
        lstm_hidden: int = config.LSTM_HIDDEN,
        lr: float = config.CONTROLLER_LR,
        entropy_coeff: float = config.ENTROPY_COEFF,
        beta: float = config.BETA,
        gamma: float = config.GAMMA,
    ):
        super().__init__()
        self.max_tasks = max_tasks
        self.action_embed_dim = action_embed_dim
        self.lstm_hidden = lstm_hidden
        self.entropy_coeff = entropy_coeff
        self.beta = beta
        self.gamma = gamma
        self.baseline = 0.0
        self.baseline_decay = 0.95

        # state_dim = similarities (max_tasks) + wasserstein (1)
        state_dim = max_tasks + 1
        input_dim = state_dim + action_embed_dim

        self.action_embed = nn.Embedding(N_ACTIONS, action_embed_dim)
        self.lstm_cell = nn.LSTMCell(input_dim, lstm_hidden)
        self.action_head = nn.Linear(lstm_hidden, N_ACTIONS)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        self.diag_log_path = None  # set externally to enable JSONL dump

    def forward(
        self,
        state_vec: torch.Tensor,
        n_layers: int,
    ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
        """
        Auto-regressively sample one action per layer.

        Parameters
        ----------
        state_vec : Tensor, shape [max_tasks+1]
            Concatenation of task similarities + Wasserstein distance.
        n_layers : int
            Number of layers to produce actions for.

        Returns
        -------
        actions    : List[int], length n_layers
        log_prob   : scalar Tensor (sum of log-probs of selected actions)
        entropy    : scalar Tensor (mean entropy across layers)
        """
        device = state_vec.device
        hx = torch.zeros(1, self.lstm_hidden, device=device)
        cx = torch.zeros(1, self.lstm_hidden, device=device)

        # Start token: action index 0 (reuse)
        prev_action = torch.zeros(1, dtype=torch.long, device=device)

        actions: List[int] = []
        log_probs: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        logits_per_layer: List[List[float]] = []

        s = state_vec.unsqueeze(0)  # [1, state_dim]

        for _ in range(n_layers):
            a_emb = self.action_embed(prev_action)          # [1, action_embed_dim]
            inp = torch.cat([s, a_emb], dim=1)              # [1, state_dim + action_embed_dim]
            hx, cx = self.lstm_cell(inp, (hx, cx))
            logits = self.action_head(hx)                   # [1, N_ACTIONS]

            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()                          # [1]

            actions.append(int(action.item()))
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            logits_per_layer.append(logits.detach().flatten().cpu().tolist())

            prev_action = action

        log_prob = torch.stack(log_probs).sum()
        entropy = torch.stack(entropies).mean()

        if self.diag_log_path is not None:
            try:
                os.makedirs(os.path.dirname(self.diag_log_path), exist_ok=True)
                with open(self.diag_log_path, 'a') as f:
                    f.write(json.dumps({
                        'actions': actions,
                        'entropy': float(entropy.item()),
                        'log_prob': float(log_prob.item()),
                        'logits': logits_per_layer,
                        'state': state_vec.detach().cpu().tolist(),
                    }) + '\n')
            except Exception:
                pass

        return actions, log_prob, entropy

    def compute_reward(
        self,
        acc_before: float,
        acc_after: float,
        params_before: int,
        params_after: int,
        curr_acc: float = 0.0,
        prev_curr_acc: float = 0.0,
    ) -> float:
        """
        Extended BNS reward:
            drop_ratio = max(0, acc_before - acc_after) / max(acc_before, 1e-8)
            up_ratio   = (params_after - params_before) / max(params_before, 1)
            curr_improvement = curr_acc - prev_curr_acc
            reward = -drop_ratio - beta * up_ratio + gamma * curr_improvement

        Three signals: don't forget, don't grow, do learn.
        """
        drop_ratio = max(0.0, acc_before - acc_after) / max(acc_before, 1e-8)
        up_ratio = (params_after - params_before) / max(params_before, 1)
        curr_improvement = curr_acc - prev_curr_acc
        reward = -drop_ratio - self.beta * up_ratio + self.gamma * curr_improvement
        return float(reward)

    def update(
        self,
        log_prob: torch.Tensor,
        entropy: torch.Tensor,
        reward: float,
    ) -> None:
        """REINFORCE update with baseline subtraction and gradient clipping."""
        if self.baseline == 0.0 and reward != 0.0:
            self.baseline = reward  # initialize with first observed reward
        advantage = reward - self.baseline
        self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * reward
        loss = -log_prob * advantage - self.entropy_coeff * entropy
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.optimizer.step()
