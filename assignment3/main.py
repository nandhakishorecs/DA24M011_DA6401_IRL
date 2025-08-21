import numpy as np
import gymnasium as gym # type: ignore
import matplotlib.pyplot as plt
from collections import defaultdict
import wandb # type: ignore
import warnings
warnings.filterwarnings('ignore')

from actions import * 
from policy import * 
from intra_q_learning import * 
from smdp_q_learning import * 
from alt_intra_q_learning import * 
from alt_smdp_q_learning import * 

from helpers import * 

wandb.init(project='da6400_assignment')
# Verify Gymnasium version
print(f"Gymnasium version: {gym.__version__}")

# Main training function for W&B sweep
def train():
    # Initialize W&B run
    run = wandb.init()
    
    # Get hyperparameters from W&B
    alpha = wandb.config.alpha
    gamma = wandb.config.gamma
    epsilon = wandb.config.epsilon
    num_episodes = wandb.config.num_episodes
    
    # Constants
    max_steps = 200  # Enforce 200 steps per episode as per Taxi-v3 documentation
    primitive_actions = [0, 1, 2, 3, 4, 5]
    option_goals = [(0, 0), (0, 4), (4, 0), (4, 3)]
    locations = {0: (0, 0), 1: (0, 4), 2: (4, 0), 3: (4, 3)}
    
    # Initialize environment with max_episode_steps=200
    env = DecodeWrapper(gym.make('Taxi-v3', max_episode_steps=200))
    
    # Run all algorithms
    smdp_Q, smdp_rewards = smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions)
    intra_Q, intra_rewards = intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions)
    alt_smdp_Q, alt_smdp_rewards = alt_smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations)
    alt_intra_Q, alt_intra_rewards = alt_intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations)
    
    # Plot and log individual reward curves
    plot_individual_rewards(smdp_rewards, intra_rewards, alt_smdp_rewards, alt_intra_rewards)
    
    # Log average rewards
    wandb.log({
        "smdp_avg_reward": np.mean(smdp_rewards),
        "intra_avg_reward": np.mean(intra_rewards),
        "alt_smdp_avg_reward": np.mean(alt_smdp_rewards),
        "alt_intra_avg_reward": np.mean(alt_intra_rewards)
    })
    
    # Close environment
    env.close()
    run.finish()

# W&B sweep configuration
sweep_configuration = {
    'method': 'grid',  # Can also use 'random' or 'bayes'
    # 'metric': {
    #     'name': 'alt_intra_avg_reward',
    #     'goal': 'maximize'
    # },
    'parameters': {
        'alpha': {
            'values': [0.001, 0.01, 0.1, 1]
        },
        'gamma': {
            'value': 0.99
        },
        'epsilon': {
            'values': [0.001, 0.01, 0.1]
        },
        'num_episodes': {
            'values': [500, 1000, 1500, 2000]
        }
    }
}

# Main execution
if __name__ == "__main__":
    # Initialize environment for single run with max_episode_steps=200
    env = DecodeWrapper(gym.make('Taxi-v3', max_episode_steps=200))
    
    # Parameters for single run
    # gamma = 0.99
    # alpha = 0.1
    # epsilon = 0.1
    # num_episodes = 1000
    # max_steps = 200  # Enforce 200 steps per episode
    # primitive_actions = [0, 1, 2, 3, 4, 5]
    # option_goals = [(0, 0), (0, 4), (4, 0), (4, 3)]
    # locations = {0: (0, 0), 1: (0, 4), 2: (4, 0), 3: (4, 3)}
    
    # # Run algorithms for single run
    # smdp_Q, smdp_rewards = smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions)
    # intra_Q, intra_rewards = intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions)
    # alt_smdp_Q, alt_smdp_rewards = alt_smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations)
    # alt_intra_Q, alt_intra_rewards = alt_intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations)
    
    # Plot individual reward curves for single run
    # plot_individual_rewards(smdp_rewards, intra_rewards, alt_smdp_rewards, alt_intra_rewards)
    
    # Initialize W&B sweep
    sweep_id = wandb.sweep(sweep_configuration, project="taxi_v3_sweep_v2")
    
    # Run sweep
    wandb.agent(sweep_id, function=train, count=48)
    
    # Close environment
    env.close()