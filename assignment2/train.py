import gymnasium as gym         # type: ignore
import wandb                    # type: ignore
import torch                    # type: ignore
from tqdm import tqdm           # type: ignore
import numpy as np
from dueling_dqn import DuelingDQNAgent
from mc_reinforce import REINFORCEAgent

def train_dqn(env_name, config, seed):
    env = gym.make(env_name)
    env.reset(seed=seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = DuelingDQNAgent(state_dim, action_dim, config)
    returns = []
    episode = 0
    step = 0

    # Truncation Condition 
    max_steps = 500 if env_name == "CartPole-v1" else 1000  

    # Add tqdm progress bar for episodes
    with tqdm(total=config["max_episodes"], desc=f"DQN {env_name} Seed {seed}") as pbar:
        while episode < config["max_episodes"]:
            state, _ = env.reset()
            episode_return = 0
            done = False
            truncated = False
            episode_steps = 0

            while not (done or truncated):
                action = agent.select_action(state)
                next_state, reward, done, truncated, _ = env.step(action)
                agent.buffer.push(state, action, reward, next_state, done or truncated)
                state = next_state
                episode_return += reward
                step += 1
                episode_steps += 1

                if len(agent.buffer) >= config["batch_size"]:
                    loss = agent.update(config["batch_size"])
                    if loss is not None and step % config["log_interval"] == 0:
                        wandb.log({"loss": loss, "epsilon": agent.epsilon, "global_step": step})

                if step % config["target_update"] == 0:
                    agent.update_target()

                if episode_steps >= max_steps:
                    truncated = True

            agent.decay_epsilon()
            returns.append(episode_return)
            episode += 1
            pbar.update(1)  # Update progress bar
            if episode % config["log_interval"] == 0:
                wandb.log({"episode": episode, "return": episode_return})

    env.close()
    return returns

def train_reinforce(env_name, config, seed):
    env = gym.make(env_name)
    env.reset(seed=seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = REINFORCEAgent(state_dim, action_dim, config)
    returns = []
    episode = 0

    # Truncation limits
    max_steps = 500 if env_name == "CartPole-v1" else 1000  

    # Add tqdm progress bar for episodes
    with tqdm(total=config["max_episodes"], desc=f"REINFORCE {env_name} Seed {seed}") as pbar:
        while episode < config["max_episodes"]:
            state, _ = env.reset()
            trajectory = []
            episode_return = 0
            done = False
            truncated = False
            episode_steps = 0

            while not (done or truncated):
                action, prob = agent.select_action(state)
                next_state, reward, done, truncated, _ = env.step(action)
                trajectory.append((state, action, reward, prob))
                state = next_state
                episode_return += reward
                episode_steps += 1

                if episode_steps >= max_steps:
                    truncated = True

            loss = agent.update(trajectory)
            returns.append(episode_return)
            episode += 1
            pbar.update(1)  # Update progress bar
            if episode % config["log_interval"] == 0:
                wandb.log({"episode": episode, "return": episode_return, "loss": loss if loss is not None else 0})

    env.close()
    return returns

def run_experiment(config=None):
    with wandb.init(config=config):
        config = wandb.config
        env_name = config["env_name"]
        algo = config["algo"]
        seed = config["seed"]
        config["gamma"] = 0.99  # Fixed as per assignment

        # Set algorithm-specific config
        if algo == "dqn":
            config["type_id"] = config["variant"]  # type1 or type2
        elif algo == "reinforce":
            config["use_baseline"] = config["variant"] == "with_baseline"  # True for with_baseline, False for without_baseline

        wandb.run.name = f"{algo}_{config['variant']}_{env_name}_seed{seed}"

        if algo == "dqn":
            returns = train_dqn(env_name, config, seed)
        else:
            returns = train_reinforce(env_name, config, seed)

        # Log final results
        wandb.log({"mean_return": np.mean(returns[-100:]), "std_return": np.std(returns[-100:])})

if __name__ == "__main__":
    # Example config for testing
    config = {
        "env_name": "CartPole-v1",
        "algo": "reinforce",
        "variant": "with_baseline",
        "seed": 0,
        "lr": 1e-3,
        # "hidden_dim": 128,
        "max_episodes": 1000,
        "batch_size": 64,
        "buffer_size": 10000,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.995,
        "target_update": 1000,
        "log_interval": 10
    }
    wandb.init(project="rl_assignment_trail_2", config=config, count = 1)
    run_experiment(config)