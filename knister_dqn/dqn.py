from __future__ import annotations
import os
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from .QNet import QNet
from .replay_buffer import ReplayBuffer


class DQN:
    """ 
    DQN Agent interacting with environment and training the QNet.

    Args:
        n_states (int): Number of states.
        n_actions (int): Number of actions.
        batch_size (int): Batch size for training.
        learning_rate (float): Learning rate for optimizer.
        learn_step (int): Number of steps between learning updates.
        gamma (float): Discount factor for future rewards.
        mem_size (int): Size of replay buffer.
        tau (float): Soft update parameter for target network.
        device (torch.device): Device to run the model on.

    methods:
        getAction(state, mask, epsilon): Select action using epsilon-greedy policy with masking.
        save2Memory(state, action, reward, next_state, done, next_mask): Save experience and learn if ready.
        learn(experiences): Update the network based on sampled experiences.
        targetUpdate(): Soft update of the target network.
        save(model_path, training_state_path, **kwargs): Save model weights and training state.
        load(model_path, training_state_path): Load model weights and training state.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        batch_size: int,
        learning_rate: float,
        learn_step: int,
        gamma: float,
        mem_size: int,
        tau: float,
        device: torch.device,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.learn_step = learn_step
        self.tau = tau
        self.device = device

        self.net_eval = QNet(n_states, n_actions).to(self.device)
        self.net_target = QNet(n_states, n_actions).to(self.device)

        # Initialize target network with the same weights as the evaluation network
        self.net_target.load_state_dict(self.net_eval.state_dict())

        self.optimizer = optim.Adam(self.net_eval.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

        self.memory = ReplayBuffer(n_actions, mem_size, batch_size, device=self.device)
        self.counter = 0

    def getAction(
        self, 
        state: np.ndarray, 
        mask: np.ndarray, 
        epsilon: float = 0.0
    ) -> int:
        """
        Epsilon-greedy action selection with masking.

        Args:
            state (numpy.ndarray): Current state.
            mask (numpy.ndarray): Valid action mask.
            epsilon (float): Exploration rate.
        Returns:
            int: Selected action.
        """
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)

        # Exploration
        if np.random.random() < epsilon:
            valid_indices = np.where(mask)[0]
            return int(np.random.choice(valid_indices))

        # Exploitation (masking + argmax direttamente su torch per evitare roundtrip CPU)
        with torch.no_grad():
            q_values = self.net_eval(state_t).squeeze(0)  # shape: [n_actions]
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            q_values = torch.where(mask_t, q_values, torch.tensor(-1e9, device=self.device))
            return int(torch.argmax(q_values).item())

    def save2Memory(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool, 
        next_mask: np.ndarray
    ):
        """
        Save experience to memory and, if ready, sample from memory and
        update the network

        Args:
            state (numpy.ndarray): Current state.
            action (int): Selected action.
            reward (float): Reward received.
            next_state (numpy.ndarray): Next state.
            done (bool): Whether the episode has ended.
            next_mask (numpy.ndarray): Valid action mask for next state.
        """
        self.memory.add(state, action, reward, next_state, done, next_mask)
        self.counter += 1

        # Perform learning every 'learn_step' steps if enough experiences are in memory
        if self.counter % self.learn_step == 0 and len(self.memory) >= self.batch_size:
            experiences = self.memory.sample()
            self.learn(experiences)

    def learn(self, experiences: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        """
        Perform a learning update using experiences sampled from the replay buffer.

        Args:
            experiences (tuple): Tuple of experiences sampled from the replay buffer.
        """
        states, actions, rewards, next_states, dones, next_masks = experiences

        # Compute target Q-values and mask invalid actions
        q_target = self.net_target(next_states).detach()
        q_target = torch.where(next_masks, q_target, torch.tensor(-1e9).to(self.device)).max(1)[0].unsqueeze(1)
        
        # Bellman equation for target Q-value
        y_j = rewards + (self.gamma * q_target * (1 - dones))
        
        # Q-value predictions from policy network
        q_eval = self.net_eval(states).gather(1, actions)

        loss = self.criterion(q_eval, y_j)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.targetUpdate()

    def targetUpdate(self):
        """
        Soft update of target network parameters.
        """ 
        for eval_param, target_param in zip(self.net_eval.parameters(), self.net_target.parameters()):
            target_param.data.copy_(self.tau * eval_param.data + (1.0 - self.tau) * target_param.data)

    def save(self, model_path: str, training_state_path: str | None = None, **kwargs: Any):
        """
        Save the model and training state.

        Args:
            model_path (str): Path to save the model weights.
            training_state_path (str, optional): Path to save the training state.
            **kwargs: Additional metadata to save with the training state.
        """
        torch.save(self.net_eval.state_dict(), model_path)

        if training_state_path is not None:
            state_data: dict[str, Any] = {
                "target_state_dict": self.net_target.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "replay_buffer": self.memory.memory,
            }
            state_data.update(kwargs)
            torch.save(state_data, training_state_path)

    def load(self, model_path: str, training_state_path: str | None = None) -> dict[str, Any]:
        """
        Load the model and if provided, the training state.

        Args:
            model_path (str): Path to load the model weights.
            training_state_path (str, optional): Path to load the training state.
        Returns:
            dict: Training state data if training_state_path is provided, otherwise empty dict.
        """
        if not os.path.isfile(model_path):
            print(f"No model found at {model_path}")
            return {}

        try:
            model_state = torch.load(model_path, map_location=self.device, weights_only=True)
        except TypeError:
            model_state = torch.load(model_path, map_location=self.device)

        self.net_eval.load_state_dict(model_state)
        self.net_target.load_state_dict(self.net_eval.state_dict())

        if training_state_path is None:
            return {}

        if not os.path.isfile(training_state_path):
            print(f"No training state found at {training_state_path}")
            return {}

        try:
            state_data = torch.load(training_state_path, map_location=self.device, weights_only=False)
        except TypeError:
            state_data = torch.load(training_state_path, map_location=self.device)
            
        self.net_target.load_state_dict(state_data["target_state_dict"])
        self.optimizer.load_state_dict(state_data["optimizer_state_dict"])
        self.memory.memory = state_data["replay_buffer"]
        return state_data