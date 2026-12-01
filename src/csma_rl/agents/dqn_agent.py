"""Deep Q-Network (DQN) and Tabular Q-Learning agents with parameter sharing for CSMA/CA."""

from collections import deque
from pathlib import Path
import random
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def get_optimal_device() -> torch.device:
    """Selects the available PyTorch device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DQN(nn.Module):
    """Feed-forward Q-value approximator network."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ReplayBuffer:
    """Fixed-capacity experience replay buffer for off-policy Q-learning."""

    def __init__(self, capacity: int = 20000):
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
        states, actions, rewards, next_states, dones = map(np.stack, zip(*batch))
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Decentralized Q-learning agent with shared policy and target networks."""

    def __init__(
        self,
        num_nodes: int = 10,
        state_dim: int = 2,
        action_dim: int = 4,
        lr: float = 5e-4,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99,
        replay_capacity: int = 20000,
        hidden_dim: int = 64,
        device: Optional[torch.device] = None,
    ):
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = device or get_optimal_device()

        self.policy_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=replay_capacity)

        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Selects discrete CW actions independently per station via epsilon-greedy policy."""
        num_agents = observations.shape[0]
        if self.epsilon >= 1.0:
            return np.random.randint(0, self.action_dim, size=num_agents)

        with torch.no_grad():
            obs_tensor = torch.as_tensor(
                observations, dtype=torch.float32, device=self.device
            )
            q_values = self.policy_net(obs_tensor)
            greedy_actions = q_values.argmax(dim=1).cpu().numpy()

        if self.epsilon <= 0.0:
            return greedy_actions

        explore_mask = np.random.rand(num_agents) < self.epsilon
        if np.any(explore_mask):
            random_actions = np.random.randint(0, self.action_dim, size=num_agents)
            greedy_actions = np.where(explore_mask, random_actions, greedy_actions)
        return greedy_actions

    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """Runs a single mini-batch Bellman MSE gradient update with gradient clipping."""
        if len(self.memory) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = (
            self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        )

        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(1)[0]
            target_q_values = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = nn.MSELoss()(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        return float(loss.item())

    def update_epsilon(self) -> None:
        """Decays epsilon toward epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target_network(self) -> None:
        """Synchronizes target network weights with policy network weights."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, file_path: str) -> None:
        """Saves policy network parameters to disk."""
        torch.save(self.policy_net.state_dict(), file_path)

    def load(self, file_path: str, eval_mode: bool = True) -> None:
        """Loads policy network parameters (fail-fast if missing) and sets eval mode."""
        if not Path(file_path).is_file():
            raise FileNotFoundError(f"Checkpoint not found: '{file_path}'")
        state_dict = torch.load(file_path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        if eval_mode:
            self.policy_net.eval()
            self.target_net.eval()
            self.epsilon = 0.0


class TabularQAgent:
    """Shared-table Q-learning control baseline (224 states x action_dim, RL-04)."""

    def __init__(
        self,
        history_length: int = 5,
        max_streak: int = 6,
        action_dim: int = 4,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99,
        q_init: float = 0.0,
        seed: Optional[int] = None,
    ):
        self.history_length = int(history_length)
        self.max_streak = int(max_streak)
        self.action_dim = int(action_dim)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = np.random.default_rng(seed)

        self.num_states = (2 ** self.history_length) * (self.max_streak + 1)
        self.q_table = np.full((self.num_states, self.action_dim), float(q_init), dtype=np.float64)
        self.visit_counts = np.zeros((self.num_states, self.action_dim), dtype=np.int64)

    def encode_state(self, obs_row: np.ndarray) -> int:
        """Encodes [H_5, collision_streak] into a discrete index in [0, 223]."""
        hist_bits = obs_row[: self.history_length].astype(int)
        hist_idx = 0
        for bit in hist_bits:
            hist_idx = (hist_idx << 1) | int(bit > 0)
        streak = min(int(obs_row[-1]), self.max_streak)
        return hist_idx * (self.max_streak + 1) + streak

    def get_actions(self, observations: np.ndarray) -> np.ndarray:
        """Selects epsilon-greedy actions with random tie-breaking."""
        num_agents = observations.shape[0]
        actions = np.zeros(num_agents, dtype=int)
        for i in range(num_agents):
            if self.rng.random() < self.epsilon:
                actions[i] = int(self.rng.integers(0, self.action_dim))
            else:
                s_idx = self.encode_state(observations[i])
                row = self.q_table[s_idx]
                max_q = np.max(row)
                best = np.flatnonzero(np.isclose(row, max_q, atol=1e-9))
                actions[i] = int(self.rng.choice(best))
        return actions

    def update_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> float:
        """Applies standard tabular Q-learning Bellman update."""
        s_idx = self.encode_state(obs)
        ns_idx = self.encode_state(next_obs)
        a = int(action)
        target = float(reward) + (
            0.0 if done else self.gamma * float(np.max(self.q_table[ns_idx]))
        )
        td_error = target - self.q_table[s_idx, a]
        self.q_table[s_idx, a] += self.alpha * td_error
        self.visit_counts[s_idx, a] += 1
        return float(td_error ** 2)

    def update_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
