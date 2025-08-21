import gymnasium as gym
import numpy as np
import wandb
from dataclasses import dataclass
from typing import Tuple, List
import yaml

@dataclass
class Config:
    gamma: float = 0.99
    n_episodes: int = 1000
    reward_shaping: bool = False  # Default: No reward shaping
    seed = 42

class SARSAAgent:
    def __init__(self, env, alpha: float, epsilon: float, state_bins: Tuple, reward_shaping: bool):
        self.env = env
        self.alpha = alpha
        self.epsilon = epsilon
        self.n_actions = env.action_space.n
        self.state_bins = state_bins
        self.reward_shaping = reward_shaping
        self.q_table = None
        self._initialize_q_table()

    def _initialize_q_table(self):
        bin_sizes = [bins[2] for bins in self.state_bins]
        self.q_table = np.zeros((*bin_sizes, self.n_actions))

    def _discretize_state(self, state: np.ndarray) -> Tuple:
        discretized = []
        for i, (low, high, bins) in enumerate(self.state_bins):
            bin_value = np.digitize(state[i], np.linspace(low, high, bins)) - 1
            discretized.append(min(max(bin_value, 0), bins - 1))
        return tuple(discretized)

    def choose_action(self, state: Tuple) -> int:
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.q_table[state])

    def train(self, config: Config) -> List[float]:
        np.random.seed(config.seed)
        returns = []
        for episode in range(config.n_episodes):
            state, _ = self.env.reset()
            state = self._discretize_state(state)
            action = self.choose_action(state)
            total_reward = 0
            done = False

            while not done:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                next_state = self._discretize_state(next_state)
                
                # Apply reward shaping only for MountainCar
                if config.reward_shaping and self.env.spec.id == "MountainCar-v0":
                    reward += abs(next_state[0] - (-0.5))
                
                next_action = self.choose_action(next_state)
                target = reward + config.gamma * self.q_table[next_state][next_action] * (1 - terminated)
                self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])
                
                state, action = next_state, next_action
                total_reward += reward
                done = terminated or truncated
            
            returns.append(total_reward)
            self.epsilon = max(0.01, self.epsilon * 0.995)
        return returns

class QLearningAgent:
    def __init__(self, env, alpha: float, tau: float, state_bins: Tuple, reward_shaping: bool):
        self.env = env
        self.alpha = alpha
        self.tau = tau
        self.n_actions = env.action_space.n
        self.state_bins = state_bins
        self.reward_shaping = reward_shaping
        self.q_table = None
        self._initialize_q_table()

    def _initialize_q_table(self):
        bin_sizes = [bins[2] for bins in self.state_bins]
        self.q_table = np.zeros((*bin_sizes, self.n_actions))

    def _discretize_state(self, state: np.ndarray) -> Tuple:
        discretized = []
        for i, (low, high, bins) in enumerate(self.state_bins):
            bin_value = np.digitize(state[i], np.linspace(low, high, bins)) - 1
            discretized.append(min(max(bin_value, 0), bins - 1))
        return tuple(discretized)

    def choose_action(self, state: Tuple) -> int:
        q_values = self.q_table[state]
        q_values_shifted = q_values - np.max(q_values)
        exp_q = np.exp(q_values_shifted / self.tau)
        probs = exp_q / (np.sum(exp_q) + 1e-10)
        return np.random.choice(self.n_actions, p=probs)

    def train(self, config: Config) -> List[float]:
        np.random.seed(config.seed)
        returns = []
        for episode in range(config.n_episodes):
            state, _ = self.env.reset()
            state = self._discretize_state(state)
            total_reward = 0
            done = False

            while not done:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                next_state = self._discretize_state(next_state)
                
                # Apply reward shaping only for MountainCar
                if config.reward_shaping and self.env.spec.id == "MountainCar-v0":
                    reward += abs(next_state[0] - (-0.5))
                
                target = reward + config.gamma * np.max(self.q_table[next_state]) * (1 - terminated)
                self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])
                
                state = next_state
                total_reward += reward
                done = terminated or truncated
            
            returns.append(total_reward)
            self.tau = max(0.1, self.tau * 0.995)
        return returns

def train():
    state_bins = {
        "CartPole-v1": (
            (-4.8, 4.8, 10),
            (-3.0, 3.0, 10),
            (-0.418, 0.418, 10),
            (-3.0, 3.0, 10),
        ),
        "MountainCar-v0": (
            (-1.2, 0.6, 10),
            (-0.07, 0.07, 10),
        )
    }

    run = wandb.init()
    config = Config(reward_shaping=wandb.config.reward_shaping)
    
    env_name = wandb.config.env_name
    algorithm = wandb.config.algorithm
    alpha = wandb.config.alpha
    env = gym.make(env_name)
    bins = state_bins.get(env_name, ())

    if algorithm == "sarsa":
        epsilon = wandb.config.epsilon
        agent = SARSAAgent(env, alpha=alpha, epsilon=epsilon, state_bins=bins, reward_shaping=config.reward_shaping)
    else:
        tau = wandb.config.tau
        agent = QLearningAgent(env, alpha=alpha, tau=tau, state_bins=bins, reward_shaping=config.reward_shaping)
    
    returns = agent.train(config)
    
    for episode, return_value in enumerate(returns):
        wandb.log({
            "episode": episode,
            "return": return_value,
            "avg_return": np.mean(returns[:episode+1])
        })
    
    run.finish()

if __name__ == "__main__":
    with open("sweep_config.yml", "r") as file:
        sweep_config = yaml.safe_load(file)
    sweep_id = wandb.sweep(sweep=sweep_config, project="Complete_sweep")
    wandb.agent(sweep_id, function=train)