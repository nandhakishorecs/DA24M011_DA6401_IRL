import numpy as np 

def epsilon_greedy(Q, state, actions, epsilon):
    """Epsilon-greedy action selection."""
    if np.random.random() < epsilon:
        return np.random.choice(actions)
    return max(actions, key=lambda a: Q[state][a])