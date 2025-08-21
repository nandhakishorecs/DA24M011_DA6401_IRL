import wandb  # type: ignore
from collections import defaultdict

from actions import * 
from policy import *

def alt_intra_option_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations):
    Q = defaultdict(lambda: defaultdict(float))
    rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < max_steps:
            actions = primitive_actions + [6, 7]
            action = epsilon_greedy(Q, state, actions, epsilon)
            
            if action < 6:
                next_state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
                episode_reward += reward
                steps += 1
                for a in actions:
                    if a < 6:
                        next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                        Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                    elif a == 6:
                        if not isinstance(state, int):
                            raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                        decoded = env.decode(state)
                        passenger_loc = decoded[2]
                        if passenger_loc < 4:
                            next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                            Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                    else:
                        if not isinstance(state, int):
                            raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                        decoded = env.decode(state)
                        passenger_loc = decoded[2]
                        if passenger_loc == 4:
                            next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                            Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
            elif action == 6:
                if not isinstance(state, int):
                    raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                decoded = env.decode(state)
                passenger_loc = decoded[2]
                if passenger_loc >= 4:
                    continue
                goal_pos = locations[passenger_loc]
                taxi_row, taxi_col = get_taxi_position(state, env)
                
                while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
                    if taxi_row < goal_pos[0]:
                        primitive_action = 0
                    elif taxi_row > goal_pos[0]:
                        primitive_action = 1
                    elif taxi_col < goal_pos[1]:
                        primitive_action = 2
                    elif taxi_col > goal_pos[1]:
                        primitive_action = 3
                    else:
                        break
                    next_state, reward, done, truncated = execute_primitive_action(env, primitive_action, max_steps)
                    episode_reward += reward
                    steps += 1
                    taxi_row, taxi_col = get_taxi_position(next_state, env)
                    for a in actions:
                        if a < 6:
                            next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                        elif a == 6:
                            if not isinstance(state, int):
                                raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                            decoded = env.decode(state)
                            p_loc = decoded[2]
                            if p_loc < 4:
                                next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                                Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                        else:
                            if not isinstance(state, int):
                                raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                            decoded = env.decode(state)
                            p_loc = decoded[2]
                            if p_loc == 4:
                                next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                                Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                    state = next_state
                    if done or truncated:
                        break
                if done or truncated:
                    break
            else:  # action == 7
                if not isinstance(state, int):
                    raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                decoded = env.decode(state)
                passenger_loc = decoded[2]
                if passenger_loc != 4:
                    continue
                goal_pos = locations[decoded[3]]
                taxi_row, taxi_col = get_taxi_position(state, env)
                
                while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
                    if taxi_row < goal_pos[0]:
                        primitive_action = 0
                    elif taxi_row > goal_pos[0]:
                        primitive_action = 1
                    elif taxi_col < goal_pos[1]:
                        primitive_action = 2
                    elif taxi_col > goal_pos[1]:
                        primitive_action = 3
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
                        elif a == 6:
                            if not isinstance(state, int):
                                raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                            decoded = env.decode(state)
                            p_loc = decoded[2]
                            if p_loc < 4:
                                next_max = max([Q[next_state][a_prime] for a_prime in actions]) if not (done or truncated) else 0
                                Q[state][a] += alpha * (reward + gamma * next_max - Q[state][a])
                        else:
                            if not isinstance(state, int):
                                raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
                            decoded = env.decode(state)
                            p_loc = decoded[2]
                            if p_loc == 4:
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
        wandb.log({"alt_intra_episode_reward": episode_reward, "episode": episode})
    
    return Q, rewards
