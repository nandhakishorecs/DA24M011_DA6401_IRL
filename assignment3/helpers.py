import gymnasium as gym # type: ignore
import matplotlib.pyplot as plt
import wandb # type: ignore

# Environment wrapper to ensure decode returns a tuple
class DecodeWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._warned_states = set()  # Track warned states to reduce warning noise
    
    def decode(self, state):
        decoded = self.env.unwrapped.decode(state)
        if not isinstance(decoded, tuple):
            decoded = tuple(decoded)
            if decoded not in self._warned_states:
                self._warned_states.add(decoded)
        return decoded

# Plotting function for individual reward curves - for local logging - not used in wandb
def plot_individual_rewards(smdp_rewards, intra_rewards, alt_smdp_rewards, alt_intra_rewards):
    # Create episodes array for x-axis
    episodes = list(range(len(smdp_rewards)))
    
    # SMDP Q-Learning Plot
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, smdp_rewards, label='SMDP Q-Learning')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('SMDP Q-Learning Reward Curve')
    plt.legend()
    plt.grid(True)
    wandb.log({"smdp_reward_curve": wandb.plot.line_series(
        xs=[episodes],
        ys=[smdp_rewards],
        keys=["SMDP Q-Learning"],
        title="SMDP Q-Learning Reward Curve",
        xname="Episode"
    )})
    plt.close()
    
    # Intra-option Q-Learning Plot
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, intra_rewards, label='Intra-option Q-Learning')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Intra-option Q-Learning Reward Curve')
    plt.legend()
    plt.grid(True)
    wandb.log({"intra_reward_curve": wandb.plot.line_series(
        xs=[episodes],
        ys=[intra_rewards],
        keys=["Intra-option Q-Learning"],
        title="Intra-option Q-Learning Reward Curve",
        xname="Episode"
    )})
    plt.close()
    
    # Alt SMDP Q-Learning Plot
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, alt_smdp_rewards, label='Alt SMDP Q-Learning')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Alt SMDP Q-Learning Reward Curve')
    plt.legend()
    plt.grid(True)
    wandb.log({"alt_smdp_reward_curve": wandb.plot.line_series(
        xs=[episodes],
        ys=[alt_smdp_rewards],
        keys=["Alt SMDP Q-Learning"],
        title="Alt SMDP Q-Learning Reward Curve",
        xname="Episode"
    )})
    plt.close()
    
    # Alt Intra-option Q-Learning Plot
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, alt_intra_rewards, label='Alt Intra-option Q-Learning')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Alt Intra-option Q-Learning Reward Curve')
    plt.legend()
    plt.grid(True)
    wandb.log({"alt_intra_reward_curve": wandb.plot.line_series(
        xs=[episodes],
        ys=[alt_intra_rewards],
        keys=["Alt Intra-option Q-Learning"],
        title="Alt Intra-option Q-Learning Reward Curve",
        xname="Episode"
    )})
    plt.close()
