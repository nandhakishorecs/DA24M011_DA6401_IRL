import wandb # type: ignore

sweep_config_dqn_cartpole = {
    "method": "grid",
    "metric": {"name": "mean_return", "goal": "maximize"},
    "parameters": {
        "env_name": {"values": ["CartPole-v1"]},
        "algo": {"values": ["dqn"]},
        "variant": {"values": ["type1", "type2"]}, 
        "seed": {"values": [42, 46]},
        "lr": {"values": [1e-4, 1e-3, 1e-2]},
        "hidden_dim": {"values": [64, 128]},
        "batch_size": {"values": [64, 128]},
        "buffer_size": {"values": [10000, 50000]},
        "epsilon_start": {"values": [0.5, 0.9]},
        "epsilon_end": {"values": [0.01, 0.1]},
        "epsilon_decay": {"values": [0.99, 0.999]},
        "target_update": {"values": [500, 1000]},
        "max_episodes": {"value": 500},
        "log_interval": {"value": 10}
    }
}

sweep_config_dqn_acrobot = {
    "method": "grid",
    "metric": {"name": "mean_return", "goal": "maximize"},
    "parameters": {
        "env_name": {"values": ["Acrobot-v1"]},
        "algo": {"values": ["dqn"]},
        "variant": {"values": ["type1", "type2"]}, 
        "seed": {"values": [42, 46]},
        "lr": {"values": [1e-4, 1e-3, 1e-2]},
        "hidden_dim": {"values": [64, 128]},
        "batch_size": {"values": [64, 128]},
        "buffer_size": {"values": [10000, 50000]},
        "epsilon_start": {"values": [0.5, 0.9]},
        "epsilon_end": {"values": [0.01, 0.1]},
        "epsilon_decay": {"values": [0.99, 0.999]},
        "target_update": {"values": [500, 1000]},
        "max_episodes": {"value": 500},
        "log_interval": {"value": 10}
    }
}

sweep_config_mcreinforce_cartpole = {
    "method": "grid",
    "metric": {"name": "mean_return", "goal": "maximize"},
    "parameters": {
        "env_name": {"values": ["CartPole-v1"]},
        "algo": {"values": ["reinforce"]},
        "variant": {"values": [ "with_baseline", "without_baseline"]},
        "seed": {"values": [42, 46]},
        "lr": {"values": [1e-4, 1e-3, 1e-2]},
        "hidden_dim": {"values": [64, 128]},
        "target_update": {"values": [500, 1000]},
        "max_episodes": {"value": 500},
        "log_interval": {"value": 10}
    }
}

sweep_config_mcreinforce_acrobot = {
    "method": "grid",
    "metric": {"name": "mean_return", "goal": "maximize"},
    "parameters": {
        "env_name": {"values": [ "Acrobot-v1"]},
        "algo": {"values": ["reinforce"]},
        "variant": {"values": [ "with_baseline", "without_baseline"]},
        "seed": {"values": [42, 46]},
        "lr": {"values": [1e-4, 1e-3, 1e-2]},
        "hidden_dim": {"values": [64, 128]},
        "target_update": {"values": [500, 1000]},
        "max_episodes": {"value": 500},
        "log_interval": {"value": 10}
    }
}

def main():
    sweep_id = wandb.sweep(sweep_config_dqn_cartpole, project="rl_assignment2_dqn_cartpole")
    wandb.agent(sweep_id, function=lambda: __import__('train').run_experiment(), count = 132)

    sweep_id = wandb.sweep(sweep_config_dqn_acrobot, project="rl_assignment2_dqn_acrobot")
    wandb.agent(sweep_id, function=lambda: __import__('train').run_experiment(), count = 132)

    sweep_id = wandb.sweep(sweep_config_mcreinforce_cartpole, project="rl_assignment2_mcreinforce_cartpole")
    wandb.agent(sweep_id, function=lambda: __import__('train').run_experiment(), count = 132)

    sweep_id = wandb.sweep(sweep_config_mcreinforce_acrobot, project="rl_assignment2_mcreinforce_acrobot")
    wandb.agent(sweep_id, function=lambda: __import__('train').run_experiment(), count = 132)

if __name__ == "__main__":
    main()