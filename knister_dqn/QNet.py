from __future__ import annotations
import torch.nn as nn


class QNet(nn.Module):

    def __init__(self, n_state_vars: int, n_actions: int, dim_hidden: int = 256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_state_vars, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_hidden // 2),
            nn.ReLU(),
            nn.Linear(dim_hidden // 2, n_actions),
        )

    def forward(self, x):
        return self.fc(x)