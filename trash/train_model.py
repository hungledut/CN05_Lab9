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


# Hyperparameters
learning_rate = 0.001
gamma = 0.99
epsilon = 1
epsilon_min = 0.05
epsilon_decay = 0.995
batch_size = 64
target_update_freq = 400
memory_size = 10000
episodes = 1000
max_step = 200

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



def select_action(state, policy_net, epsilon):
    rand_value = random.random()
    if rand_value < epsilon:
        return env.action_space.sample()  # Explore
    else:
        state = torch.FloatTensor(state).unsqueeze(0)
        q_values = policy_net(state.to(device))
        return torch.argmax(q_values).item()  # Exploit

# Function to optimize the model using experience replay
def optimize_model():
    if len(memory0) < batch_size:
        return

    batch0 = random.sample(memory0, batch_size)
    UAV0_batch, action0_batch, reward0_batch, next_UAV0_batch = zip(*batch0)

    UAV0_batch = torch.FloatTensor(UAV0_batch).to(device)
    action0_batch = torch.LongTensor(action0_batch).unsqueeze(1).to(device)
    reward0_batch = torch.FloatTensor(reward0_batch).to(device)
    next_UAV0_batch = torch.FloatTensor(next_UAV0_batch).to(device)

    # Compute Q-values for current states
    q_values0 = policy_net0(UAV0_batch.to(device)).gather(1, action0_batch.to(device)).squeeze()

    # Compute target Q-values using the target network
    with torch.no_grad():
        max_next_q_values0 = target_net0(next_UAV0_batch).max(1)[0]
        target_q_values0 = reward0_batch + gamma * max_next_q_values0

    loss0 = nn.MSELoss()(q_values0, target_q_values0.to(device))

    optimizer0.zero_grad()
    loss0.backward()
    optimizer0.step()

if __name__ == '__main__':
    print('device: ', device)
    env = UAV_Env()
    policy_net0 = DQN(102, 5).to(device)
    target_net0 = DQN(102, 5).to(device)
    optimizer0 = optim.Adam(policy_net0.parameters(), lr=learning_rate)
    memory0 = deque(maxlen=memory_size)

    # Main training loop
rewards_per_episode = []
percentage_user_episode = []
steps_done = 0
done = False


for episode in range(1,episodes+1):
    O_UAV0 = env.reset()
    episode_reward0 = 0
    # episode_reward1 = 0
    # episode_reward2 = 0
    N_UAV0_t= 0
    l_t_0 = 0
    w = 0.5
    percentage_users = []

    # the maximum step of one episode
    count = 0

    # One episode (One Trajectory)
    while not done:
        if count >= max_step:
          break
        action0 = select_action(O_UAV0, policy_net0, epsilon)
        next_O_UAV0, N_UAV0 = env.step([action0])

        if N_UAV0 > N_UAV0_t:
            l_t_0 = 1
        elif N_UAV0 < N_UAV0_t:
            l_t_0 = -1
        else:
            l_t_0 = 0

        N_UAV0_t = N_UAV0
        reward0 = N_UAV0
        episode_reward0 += reward0

        # Store transition in memory
        memory0.append((O_UAV0, action0, reward0, next_O_UAV0))
        # Update state
        O_UAV0 = next_O_UAV0
        # Optimize model
        optimize_model()

        # Update target network periodically
        if steps_done % target_update_freq == 0:
            target_net0.load_state_dict(policy_net0.state_dict())

        steps_done += 1
        count += 1

        percentage_users.append(N_UAV0_t*100/250)

    sum_reward_3UAV = episode_reward0 
    rewards_per_episode.append(sum_reward_3UAV)
    percentage_user_episode.append(N_UAV0_t*100/250)
    # Decay epsilon
    print('Episode ',episode,': The percentage of satisfied users = ', N_UAV0_t*100/250 , '%', '. The total reward of UAV = ', sum_reward_3UAV)
    if episode % 20 == 0:
        plt.figure()
        env.plot()
        plt.plot(percentage_users)
        plt.ylim(0, 100)
        plt.xlabel('Movement step')
        plt.ylabel('The percentage of satisfied users (%)')
        plt.title('The percentage of satisfied users on each step')
        plt.savefig("result_step.png")
        # plt.show()
        plt.close()

        ################ save model ######################
        torch.save(target_net0.state_dict(), 'policy_weights.pth')
        # torch.save(policy_net1.state_dict(), 'policy1_weights.pth')
        # torch.save(policy_net2.state_dict(), 'policy2_weights.pth')

    epsilon = max(epsilon_min, epsilon_decay * epsilon)

avg_rewards = []
for i in range(0,len(rewards_per_episode)-50,50):
    a = np.mean(rewards_per_episode[i:i+50])
    for j in range(50):
        avg_rewards.append(a)

plt.figure()
plt.plot(rewards_per_episode, label = 'reward on each 1 episode')
plt.plot(avg_rewards, label = 'average reward on each 5 episode')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('The total reward each episode')
plt.legend()
plt.savefig("result_reward.png")
# plt.show()
plt.close()

avg_user = []
for i in range(0,len(percentage_user_episode)-50,50):
    a = np.mean(percentage_user_episode[i:i+50])
    for j in range(50):
        avg_user.append(a)

plt.figure()
plt.plot(percentage_user_episode, label = 'the percentage of users on each 1 episode')
plt.plot(avg_user, label = 'the percentage of on each 5 episode')
plt.xlabel('Episode')
plt.ylabel('The percentage of users')
plt.title('The percentage of users each episode')
plt.legend()
plt.savefig("result_user.png")
# plt.show()
plt.close()