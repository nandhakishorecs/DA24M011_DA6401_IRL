from collections import defaultdict
from actions import * 
from policy import * 

import wandb                # type: ignore

# Alternative SMDP Q-Learning
def alt_smdp_q_learning(env, num_episodes, alpha, gamma, epsilon, max_steps, primitive_actions, locations):
    Q = defaultdict(lambda: defaultdict(float))
    rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < max_steps:
            actions = primitive_actions + [6, 7]  # 6: to passenger, 7: to destination
            action = epsilon_greedy(Q, state, actions, epsilon)
            
            if action < 6:
                next_state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
                episode_reward += reward
                steps += 1
                next_max = max([Q[next_state][a] for a in actions]) if not (done or truncated) else 0
                Q[state][action] += alpha * (reward + gamma * next_max - Q[state][action])
            elif action == 6:
                next_state, option_reward, done, option_steps = alt_move_to_passenger(env, state, max_steps, locations)
                episode_reward += option_reward
                steps += option_steps
                next_max = max([Q[next_state][a] for a in actions]) if not done else 0
                Q[state][action] += alpha * (option_reward + (gamma ** option_steps) * next_max - Q[state][action])
            else:  # action == 7
                next_state, option_reward, done, option_steps = alt_move_to_destination(env, state, max_steps, locations)
                episode_reward += option_reward
                steps += option_steps
                next_max = max([Q[next_state][a] for a in actions]) if not done else 0
                Q[state][action] += alpha * (option_reward + (gamma ** option_steps) * next_max - Q[state][action])
                
            state = next_state
            if done or truncated:
                break
                
        rewards.append(episode_reward)
        wandb.log({"alt_smdp_episode_reward": episode_reward, "episode": episode})
    
    return Q, rewards