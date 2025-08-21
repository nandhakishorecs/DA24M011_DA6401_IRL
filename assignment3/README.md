[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/-mbuoKgn)

# DA6400 - Introduction to Reinforcement Learning 
## Programming Assignment 3

**Course Instructor**: Prof Balaraman Ravindran <br>
**Submitted by**(Equal Contribution): 
- Nandhakishore C S (DA24M011)
- Gokulakrishnan B (DA24M007)

### Setup 

The github repository contains to code to run SMDP Q Learning and Intra Options Q Learning for Taxi-v3 environment . <br>

Follow the instructions given below to reproduce the experiments: <br>

All the experiments are performed in Linux / Unix based environments. 

1. Create a Python virtual environment: 
```console
$ python3 -m venv .venv
$ source .venv/bin/activate 
```

2. The following packages / libraries are needed to implement MC REINFORCE and Dueling DQN algorithms. 

```text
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
├── actions.py
├── alt_intra_q_learning.py
├── alt_smdp_q_learning.py
├── helpers.py
├── intra_q_learning.py
├── main.py
├── plots
│   ├── Alt_SMDP_Q_Learning.png
│   ├── Alternate_Intra_Options_Q_Learning.png
│   ├── Intra_Options_Q_Learning.png
│   └── SMDP_Q_Learning.png
├── policy.py
├── README.md
├── requirements.txt
└── smdp_q_learning.py

```
The .py files have the details as follows: 
- **actions.py**: Code for implementing primitive actions in Taxi-v3
- **policy.py**: $\epsilon$ - greedy policy implementation
- **train.py**: User defined functions to do experiments with custom hyper parameters. To reproduce a specific run, update the config dictionary and run the file. 
- **algorithms**: There are four different files which implement SMDP Q Learning, Intra Options Q Learning, Alternate SMDP Q learning, Alternate Intra Options Q learning

4. To run the experiments, run the sweep.py file in command line. 
```console
$ python3 main.py
```
### Wandb logs: 
Wandb log with the plots can be found [here](https://wandb.ai/da6400_assignment/taxi_v3_sweep_v2?nw=nwusernandhakishorecs). 

### LaTeX Report: 
A LaTeX report with all the observations and hyper parameter configurations can be found [here](https://www.overleaf.com/read/xwttzpcpcwbc#229e22).