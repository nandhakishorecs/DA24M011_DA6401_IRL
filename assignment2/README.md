[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/to1Zk60e)


# DA6400 - Introduction to Reinforcement Learning 
## Programming Assignment 2 

**Course Instructor**: Prof Balaraman Ravindran <br>
**Submitted by**: 
- Nandhakishore C S (DA24M011)
- Gokulakrishnan B (DA24M007)

### Setup 

The github repository contains to code to run Monte Carlo (MC) REINFORCE and Dueling Deep Q Learning in Acrobot and Cartpole environments. <br>

Follow the instructions given below to reproduce the experiments: <br>

All the experiments are performed in Linux / Unix based environments. 

1. Create a Python virtual environment: 
```console
$ python3 -m venv .venv
$ source .venv/bin/activate 
```

2. The following packages / libraries are needed to implement MC REINFORCE and Dueling DQN algorithms. 

```text
torch>=2.0.0
gymnasium>=0.29.0
numpy>=1.24.0
wandb>=0.16.0
```
Install these packages in the created Python virtual environment using a requirements.txt
```console 
(.venv) $ pip install -r requirements.txt
```

3. The directory structure is as follows: 
```console 
.
├── dueling_dqn.py
├── mc_reinforce.py
├── README.md
├── requirements.txt
├── sweep.py
└── train.py
```
The .py files have the details as follows: 
- **dueling_dqn.py**: Code for implementing two variants of Dueling DQN 
- **mc_reinforce.py**: Code for implementing MC Reinforce with and without baseline
- **train.py**: User defined functions to do experiments with custom hyper parameters. To reproduce a specific run, update the config dictionary and run the file. 
- **sweep.py**: a wandb sweep file to run experiments with different hyperparameters. 

4. To run the experiments, run the sweep.py file in command line. 
```console
$ python3 sweep.py
```
### Wandb logs: 
1. MC Reinforce: 
    - [Acrobot](https://wandb.ai/da6400_assignment/rl_assignment2_mcreinforce_acrobot?nw=nwusernandhakishorecs)
    - [CartPole](https://wandb.ai/da6400_assignment/rl_assignment2_mcreinforce_cartpole?nw=nwusernandhakishorecs)
2. Dueling DQN: 
    - [Acrobot](https://wandb.ai/da6400_assignment/rl_assignment2_dqn_acrobot?nw=nwusernandhakishorecs)
    - [CartPole](https://wandb.ai/da6400_assignment/rl_assignment2_dqn_cartpole?nw=nwusernandhakishorecs)
### Wandb Report:
A report with all the plots can be found [here](https://api.wandb.ai/links/da6400_assignment/uuf1qoqk). 

### LaTeX Report: 
A LaTeX report with all the observations and hyper parameter configurations can be found [here](https://www.overleaf.com/6622594853xhvkhqqvpzdf#615712).