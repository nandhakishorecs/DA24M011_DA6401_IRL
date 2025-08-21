# SMDP Q-Learning
from collections import defaultdict
import wandb                     # type: ignore
from actions import * 
from policy import *

def smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions):
    Q = defaultdict(lambda: defaultdict(float))
    rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < max_steps:
            actions = primitive_actions + list(range(4))  # 0-5: primitive, 6-9: options
            action = epsilon_greedy(Q, state, actions, epsilon)
            
            if action < 6:  # Primitive action
                next_state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
                episode_reward += reward
                steps += 1
                next_max = max([Q[next_state][a] for a in actions]) if not (done or truncated) else 0
                Q[state][action] += alpha * (reward + gamma * next_max - Q[state][action])
            else:  # Option
                option_idx = action - 6
                goal_pos = option_goals[option_idx]
                next_state, option_reward, done, option_steps = move_to_location(env, state, goal_pos, max_steps)
                episode_reward += option_reward
                steps += option_steps
                next_max = max([Q[next_state][a] for a in actions]) if not done else 0
                Q[state][action] += alpha * (option_reward + (gamma ** option_steps) * next_max - Q[state][action])
                
            state = next_state
            if done or truncated:
                break
                
        rewards.append(episode_reward)
        wandb.log({"smdp_episode_reward": episode_reward, "episode": episode})
    
    return Q, rewards