"""Deep Q-Network (DQN) implementation with parameter sharing for CSMA/CA."""

from collections import deque
import random
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def get_optimal_device() -> torch.device:
    """Detects and returns the most performant available PyTorch computation device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DQN(nn.Module):
    """Multi-Layer Perceptron representing the Q-value function approximator."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Experience replay buffer for off-policy Q-learning."""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network agent operating across homogeneous stations via parameter sharing.

    All nodes share the same policy network weights, which enables decentralized
    execution while pooling training experiences into a shared replay memory.
    """

    def __init__(
        self,
        num_nodes: int = 10,
        state_dim: int = 2,
        action_dim: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        replay_capacity: int = 10000,
        hidden_dim: int = 64,
        device: Optional[torch.device] = None,
    ):
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = device or get_optimal_device()

        # Policy & Target Networks
        self.policy_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=replay_capacity)

        # Exploration scheduling
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Selects actions for all nodes using an epsilon-greedy policy.

        Args:
            observations: Array of shape (num_nodes, state_dim).

        Returns:
            np.ndarray: Selected discrete actions for each node.
        """
        # Epsilon exploration
        if np.random.rand() <= self.epsilon:
            return np.random.randint(0, self.action_dim, size=self.num_nodes)

        # Greedy exploitation
        with torch.no_grad():
            obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
            q_values = self.policy_net(obs_tensor)
            actions = q_values.argmax(dim=1).cpu().numpy()

        return actions

    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """Performs one gradient descent step on a mini-batch from replay memory.

        Returns:
            Optional[float]: Scalar loss value, or None if buffer has insufficient samples.
        """
        if len(self.memory) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        # Predicted Q-value for chosen actions: Q(s, a)
        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-value: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(1)[0]
            target_q_values = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = nn.MSELoss()(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    def update_epsilon(self) -> None:
        """Decays the exploration rate according to the scheduled decay factor."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target_network(self) -> None:
        """Copies policy network weights to the target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, file_path: str) -> None:
        """Saves policy network weights to disk."""
        torch.save(self.policy_net.state_dict(), file_path)

    def load(self, file_path: str, eval_mode: bool = True) -> None:
        """Loads policy network weights from disk."""
        state_dict = torch.load(file_path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        if eval_mode:
            self.policy_net.eval()
            self.target_net.eval()
            self.epsilon = 0.0
