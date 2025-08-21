## DA6400 - Introduction to Reinforcement Learning 
### Programming Assignment 1 

**Course Instructor**: <br>
Prof Balaraman Ravindran <br>
**Submitted by**: <br>
Nandhakishore (DA24M011) Gokulakrishnan (DA24M007), Graduate Students, MTech - Data Science and AI <br>


### Setup: 
1. Mount this repository in a directory and create a python virtual environment. 
```console
$ python3 -m venv .venv
$ source .venv/bin/activate 
```
2. All the code written are in Python3.8 or above. Install the necessary libraries / packages 
``` console 
$ pip install -r requirements.txt
```
The following packages will be installed: 
- gymnasium 
- minigrid 
- numpy 
- PyYAML 
- wandb 

3. The experiments are logged in wandb and you will need a wandb account to run the code. Create an account and paste the API Key to enable logging 
```console
$ wandb login <API ID>
```
4. The repository is structured as follows:
(Ensure that the .yml files and corresponding .py files are in the same directory.)  
```console
.
├── README.md
├── bonus.py
├── main.py
├── requirements.txt
├── sweep_config.yml
└── sweep_config_bonus.yml
```

5. The file [main.py](https://github.com/DA6400-RL-JanMay2025/DA24M011_DA24M007_PA_1/blob/main/main.py) contains code for learning CartPole and MountainCar environments whereas (main questions), [bonus.py](https://github.com/DA6400-RL-JanMay2025/DA24M011_DA24M007_PA_1/blob/main/bonus.py) contains the code for leanring the minigrid environment (bonus question). 

### Observations: 
The plots generated from the sweeps can be [found here]( https://wandb.ai/da6400_assignment/bonus_v1/reports/DA6400-Programming-Assignment-Report--VmlldzoxMjA0OTI4MQ) <br>

The Report for the project can be [found here](https://www.overleaf.com/read/kqbjkwfbfcqq#ec7ffe) 