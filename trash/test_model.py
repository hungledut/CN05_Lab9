import gymnasium as gym
import numpy as np
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# import our customed uav-environment and policy
from UAV_environment import UAV_Env
from policy import DQN
max_step = 200
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':
    policy0 = DQN(204, 5).to(device)
    policy0.load_state_dict(torch.load('policy0_weights.pth'))
    env = UAV_Env()

    ###### test model ##########
    O_UAV0 = env.reset()
    for _ in range(max_step):
        q_values_0 = policy0(torch.FloatTensor(O_UAV0).unsqueeze(0).to(device))
        action0 = torch.argmax(q_values_0).item()
        O_UAV0, N_UAV0 = env.step([action0])
    env.plot()