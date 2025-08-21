from collections import defaultdict
from actions import * 
from policy import * 

import wandb                    # type: ignore

# Intra-option Q-Learning
def intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, option_goals, primitive_actions):
    Q = defaultdict(lambda: defaultdict(float))
    rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < max_steps:
            actions = primitive_actions + list(range(4))
            action = epsilon_greedy(Q, state, actions, epsilon)
            
            if action < 6:  # Primitive action
                next_state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
                episode_reward += reward
                steps += 1
                for a in actions:
                    if a < 6:
                        next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                        Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                    else:
                        option_idx = a - 6
                        goal_pos = option_goals[option_idx]
                        taxi_row, taxi_col = get_taxi_position(state, env)
                        if (taxi_row, taxi_col) != goal_pos:
                            next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                            Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
            else:  # Option
                option_idx = action - 6
                goal_pos = option_goals[option_idx]
                taxi_row, taxi_col = get_taxi_position(state, env)
                
                while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
                    if taxi_row < goal_pos[0]:
                        primitive_action = 0  # south
                    elif taxi_row > goal_pos[0]:
                        primitive_action = 1  # north
                    elif taxi_col < goal_pos[1]:
                        primitive_action = 2  # east
                    elif taxi_col > goal_pos[1]:
                        primitive_action = 3  # west
                    else:
                        break
                    next_state, reward, done, truncated = execute_primitive_action(env, primitive_action, max_steps)
                    episode_reward += reward
                    steps += 1
                    taxi_row, taxi_col = get_taxi_position(next_state, env)
                    for a in actions:
                        if a < 6:
                            next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                            Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                        else:
                            opt_idx = a - 6
                            opt_goal = option_goals[opt_idx]
                            if (taxi_row, taxi_col) != opt_goal:
                                next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                                Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                    state = next_state
                    if done or truncated:
                        break
                if done or truncated:
                    break
            
            state = next_state
            if done or truncated:
                break
                
        rewards.append(episode_reward)
        wandb.log({"intra_episode_reward": episode_reward, "episode": episode})
    
    return Q, rewards