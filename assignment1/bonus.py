import gymnasium as gym
import minigrid # type: ignore
import numpy as np
import wandb
from dataclasses import dataclass
from typing import Tuple, List
import yaml

@dataclass
class Config:
    gamma: float = 0.99
    n_episodes: int = 1000
    reward_shaping: bool = True  # Enable/Disable reward shaping
    seed = 42

class SARSAAgent:
    def __init__(self, env, alpha: float, epsilon: float, reward_shaping: bool):
        self.env = env
        self.alpha = alpha
        self.epsilon = epsilon
        self.reward_shaping = reward_shaping
        self.n_actions = env.action_space.n
        self.q_table = {}
    
    def _discretize_state(self, state) -> Tuple:
        if isinstance(state, dict):  # Check if state is a dictionary
            state = state["image"]  # Extract the grid representation
        return tuple(state.flatten())


    def choose_action(self, state: Tuple) -> int:
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.q_table.get(state, np.zeros(self.n_actions)))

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

                if config.reward_shaping:
                    reward = self._apply_reward_shaping(reward, terminated)

                next_action = self.choose_action(next_state)
                target = reward + config.gamma * self.q_table.get(next_state, np.zeros(self.n_actions))[next_action] * (1 - terminated)
                self.q_table.setdefault(state, np.zeros(self.n_actions))[action] += self.alpha * (target - self.q_table[state][action])

                state, action = next_state, next_action
                total_reward += reward
                done = terminated or truncated

            returns.append(total_reward)
            self.epsilon = max(0.01, self.epsilon * 0.995)
        return returns

    def _apply_reward_shaping(self, reward, terminated):
        reward -= 1  # Small penalty per step
        if terminated:
            reward = 10 if reward == 0 else -5  # Bonus for reaching goal, penalty for collision
        return reward


class QLearningAgent(SARSAAgent):
    def __init__(self, env, alpha: float, tau: float, reward_shaping: bool):
        super().__init__(env, alpha, 0, reward_shaping)
        self.tau = tau

    def choose_action(self, state: Tuple) -> int:
        q_values = self.q_table.get(state, np.zeros(self.n_actions))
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

                if config.reward_shaping:
                    reward = self._apply_reward_shaping(reward, terminated)

                target = reward + config.gamma * np.max(self.q_table.get(next_state, np.zeros(self.n_actions))) * (1 - terminated)
                self.q_table.setdefault(state, np.zeros(self.n_actions))[action] += self.alpha * (target - self.q_table[state][action])

                state = next_state
                total_reward += reward
                done = terminated or truncated

            returns.append(total_reward)
            self.tau = max(0.1, self.tau * 0.995)
        return returns


def train():
    run = wandb.init()
    config = Config()
    
    
    env_name = "MiniGrid-Dynamic-Obstacles-5x5-v0"
    algorithm = wandb.config.algorithm
    alpha = wandb.config.alpha
    reward_shaping = wandb.config.reward_shaping
    
    env = gym.make(env_name)

    if algorithm == "sarsa":
        epsilon = wandb.config.epsilon
        agent = SARSAAgent(env, alpha=alpha, epsilon=epsilon, reward_shaping=reward_shaping)
    else:
        tau = wandb.config.tau
        agent = QLearningAgent(env, alpha=alpha, tau=tau, reward_shaping=reward_shaping)
    
    returns = agent.train(config)
    
    for episode, return_value in enumerate(returns):
        wandb.log({
            "episode": episode,
            "return": return_value,
            "avg_return": np.mean(returns[:episode+1])
        })
    
    run.finish()


if __name__ == "__main__":
    with open("sweep_config_bonus.yml", "r") as file:
        sweep_config = yaml.safe_load(file)
    sweep_id = wandb.sweep(sweep=sweep_config, project="bonus_v1")
    wandb.agent(sweep_id, function=train)
