import torch                    # type: ignore
import torch.nn as nn           # type: ignore
import torch.optim as optim     # type: ignore
import numpy as np
import random
from collections import deque

class DuelingDQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, type_id="type1"):
        super(DuelingDQN, self).__init__()
        self.type_id = type_id
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.value = nn.Linear(hidden_dim, 1)
        self.advantage = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.feature(state)
        value = self.value(x)
        advantage = self.advantage(x)
        if self.type_id == "type1":
            # Type-1: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
            q = value + (advantage - advantage.mean(dim=1, keepdim=True))
        else:
            # Type-2: Q(s,a) = V(s) + (A(s,a) - max(A(s,a')))
            q = value + (advantage - advantage.max(dim=1, keepdim=True)[0])
        return q

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.array(state), action, reward, np.array(next_state), done

    def __len__(self):
        return len(self.buffer)

class DuelingDQNAgent:
    def __init__(self, state_dim, action_dim, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.q_net = DuelingDQN(state_dim, action_dim, config["hidden_dim"], config["type_id"]).to(self.device)
        self.target_net = DuelingDQN(state_dim, action_dim, config["hidden_dim"], config["type_id"]).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config["lr"])
        self.buffer = ReplayBuffer(config["buffer_size"])
        self.epsilon = config["epsilon_start"]
        self.action_dim = action_dim
        self.gamma = config["gamma"]

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state)
        return q_values.argmax().item()

    def update(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            targets = rewards + (1 - dones) * self.gamma * next_q_values

        loss = nn.MSELoss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.config["epsilon_end"], self.epsilon * self.config["epsilon_decay"])