from __future__ import annotations
import random
from collections import deque
import numpy as np
import torch


class ReplayBuffer:
    """
    Experience Replay Buffer to store experiences.

    Args:
        n_actions (int): Number of actions in the environment
        memory_size (int): Maximum size of the replay buffer
        batch_size (int): Batch size for sampling experiences
    """

    def __init__(self, n_actions: int, memory_size: int, batch_size: int, device: torch.device):
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.memory = deque(maxlen=memory_size)
        self.device = device

    def __len__(self):
        return len(self.memory)

    def add(self, 
        state: np.ndarray, 
        action: int,
        reward: float, 
        next_state: np.ndarray, 
        done: bool, 
        next_mask: np.ndarray
    ):
        """
        Add a new experience to the replay buffer.

        Args:
            state (np.ndarray): Current state of the environment
            action (int): Action taken in the environment
            reward (float): Reward received after taking the action
            next_state (np.ndarray): Next state of the environment
            done (bool): Whether the episode has ended
            next_mask (np.ndarray): Next mask for the environment
        """
        self.memory.append(
            {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": done,
                "mask": next_mask,
            }
        )

    def sample(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a batch of random experiences from the replay buffer.

        Returns:
            tuple: A tuple containing the sampled experiences
        """
        experiences = random.sample(self.memory, self.batch_size)

        states = torch.from_numpy(np.vstack([e["state"] for e in experiences])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e["action"] for e in experiences])).long().to(self.device)
        rewards = torch.from_numpy(np.vstack([e["reward"] for e in experiences])).float().to(self.device)
        next_states = torch.from_numpy(np.vstack([e["next_state"] for e in experiences])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e["done"] for e in experiences]).astype(np.uint8)).float().to(self.device)
        next_masks = torch.from_numpy(np.vstack([e["mask"] for e in experiences])).bool().to(self.device)

        return (states, actions, rewards, next_states, dones, next_masks)