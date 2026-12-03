import numpy as np
import math
import gymnasium as gym
import matplotlib.pyplot as plt
import random
from matplotlib.patches import Circle

class UAV_Env(gym.Env):
    def __init__(self,
        ###################### UAV Environment #########################
        users = 200,
        uavs = 1,
        size = 2000,
        UAV_coverage = 400,
        v0 = 30, # UAV's velocity (m/s)
        tau = 1,
        h_UAV = 200, # (m)
        noise_power = 1e-12, # (W)
        P_UAV = 7, # (W) -> 
        B_RF = 600e6, # (Hz) 
        r_th = 100e6, # (bps) ~ 20Mbps
        max_step = 200,
        grid_num = 10,
        ####### Train or Test ? #######
        test = False,
        ###### Gauss-Markov Mobility Model for User Moving #########
        user_moving_percent = 0.2 # percentage of user moving
        ):

        ############## UAV Environment ##################################
        self.users = users
        self.uavs = uavs
        self.size = size
        self.UAV_coverage = UAV_coverage
        self.v_0 = v0
        self.tau = tau
        self.h_UAV = h_UAV

        self.noise_power = noise_power
        self.P_UAV = P_UAV
        self.B_RF = B_RF
        self.r_th = r_th
        ####
        self.K = 50
        self.psi_L = 1
        self.psi_M = 1
        self.d = 1
        self.lambda_c = 0.05
        self.alpha = 2.7
        ####
        self.max_step = max_step
        self.uavs_location = np.zeros((2, self.uavs))

        self.users_location = np.clip(np.random.normal(loc=1000, scale=200, size=(2, self.users)),0,1999)
        self.satisfied_users = np.zeros(self.users)
        self.rate_UAV = np.zeros(self.users) - 1000
        self.UAV0_behavior = np.zeros((2, self.max_step))
        self.step_ = 0
        self.grid_num = grid_num
        self.grid_size = self.size/self.grid_num
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        # Dictionary maps the abstract actions to the directions
        self.action_space = gym.spaces.Discrete(5)
        self._action_to_direction = {
            0: np.array([0, 0]),  # remain stationary
            1: np.array([0,self.v_0*self.tau]),  # up
            2: np.array([-self.v_0*self.tau, 0]),  # left
            3: np.array([0, -self.v_0*self.tau]),  # down
            4: np.array([self.v_0*self.tau, 0]),  # right
        }

        ##### Train or Test ??? ###########
        self.test = test
        ###### Gauss-Markov Mobility for User Moving ###############
        self.s_markov = np.zeros(self.users)
        self.d_markov = np.zeros(self.users)
        self.s_mean = 0.67
        self.d_mean = 90* (180/np.pi) # convert to radian
        self.al = 0.5
        self.random_user_list = random.sample(list(range(self.users)), 20)
        self.user_moving_percent = user_moving_percent

    def users_markov(self,random_user_list):
        s_random = np.random.normal(0, 1)
        d_random = np.random.normal(0, 45)
        self.s_markov = self.al*self.s_markov + (1-self.al)*self.s_mean + math.sqrt(1-self.al**2)*s_random
        self.d_markov = self.al*self.d_markov + (1-self.al)*self.d_mean + math.sqrt(1-self.al**2)*d_random
        for i in random_user_list:
            self.users_location[0,i] += self.s_markov[i]*math.cos(self.d_markov[i])
            self.users_location[1,i] += self.s_markov[i]*math.sin(self.d_markov[i])
        self.users_location = np.clip(self.users_location,0,self.size)

    def users_inside_UAV_coverage(self,d_UAV):
        # UAV Coverage
        connect_tem = np.zeros((self.uavs,self.users))
        for n in range(self.users):
            for k in range(self.uavs):
                if d_UAV[k,n] <= self.UAV_coverage:   # if < 400 (m) -> connect , may be connected to multiple UAVs
                    connect_tem[k,n] = 1
        return connect_tem
    def path_loss_UAV(self,d_UAV):
        gain_UAV = np.zeros((self.uavs,self.users))
        for n in range(self.users):
            for k in range(self.uavs):
                psi_UAV = math.sqrt(self.K/(1+self.K))*self.psi_L + math.sqrt(1/(1+self.K))*self.psi_M
                theta = -20*math.log10(4*3.14*self.d/self.lambda_c) # (dB)
                theta = 10**(theta/10)
                g_UAV = (abs(psi_UAV)**2)*theta*(math.sqrt((d_UAV[k,n])**2 + (self.h_UAV)**2)/self.d)**(-self.alpha)
                gain_UAV[k,n] = g_UAV
        return gain_UAV
    def distance_UAVs_users(self):
        d_UAV = np.zeros((self.uavs,self.users))
        for n in range(self.users):
            for k in range(self.uavs):
                d_UAV[k,n] = np.linalg.norm(self.users_location[:,n] - self.uavs_location[:,k])
        return d_UAV
    def step(self,actions):
        ########################### Reset each step ##################################################
        self.satisfied_users = np.zeros(self.users)
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.users_markov(self.random_user_list) # Gauss-Markov mobility model for User moving
        self.P_UAV = 7
        ##############################################################################################

        ################################# UAVs take the actions ################################################
        for (action,k) in zip(actions,range(self.uavs)):
            self.uavs_location[:,k] += self._action_to_direction[action]

        self.uavs_location = np.clip(self.uavs_location, 0,self.size) # Restrict UAVs' coordinates

        ####################################### UAV behavior ##########################################################
        self.UAV0_behavior[:,self.step_] = self.uavs_location[:,0]
        self.step_ += 1

        ###########################################################################################

        ## Distance
        d_UAV = self.distance_UAVs_users()

        # UAV Coverage
        connect_tem = self.users_inside_UAV_coverage(d_UAV)
        ## Signal-to-noise ratio(SNR)
        gain_UAV = self.path_loss_UAV(d_UAV)

        gain_UAV = gain_UAV*connect_tem

        P_total_needed = np.zeros((self.uavs,self.users))
        for i in range(gain_UAV.shape[1]):
            if gain_UAV[0,i] == 0:
                P_total_needed[0,i] = 10000
            else:
                P_total_needed[0,i] = 2**(self.r_th/self.B_RF - 1) * (self.noise_power/gain_UAV[0,i])
        P_total_needed_index = np.argsort(P_total_needed)

        # JUST ONE UAV , IF MULTIPLE UAVS, please change this one
        for i in range(P_total_needed_index.shape[1]):
            if self.P_UAV < P_total_needed[0,P_total_needed_index[0,i]]:
                break

            self.P_UAV -= P_total_needed[0,P_total_needed_index[0,i]]
            self.satisfied_users[P_total_needed_index[0,i]] = 1
        ##############################

        ##################### Heat map of Users ###########################
        users_list = []
        for i in range(self.users):
            users_list.append([self.users_location[0,i],self.users_location[1,i]])

        if len(users_list) > 0:
            for i in range(len(users_list)):
                x = int(users_list[i][0]//self.grid_size)
                y = int(users_list[i][1]//self.grid_size)
                self.heatmap_users[x,y] += 1



        O_UAV0 = np.concatenate((self.uavs_location[:,0],np.reshape(self.heatmap_users,self.grid_num**2)))
        N_UAV0 = np.sum(self.satisfied_users)

        return O_UAV0, N_UAV0

    def plot(self):
        ######################################### For Visualization ################################

        ## Distance
        d_UAV = self.distance_UAVs_users()

        plt.figure()
        ################################################################################################

        # Lấy axes hiện tại
        ax = plt.gca()
        # Vẽ hình tròn quanh điểm
        circle0 = Circle((self.uavs_location[0,0],self.uavs_location[1,0]), self.UAV_coverage, fill=False, color='r', linewidth=1)
        ax.add_patch(circle0)
        plt.gca().set_aspect('equal')
        # Cài đặt giới hạn hiển thị
        plt.xlim(-50, self.size + 50)
        plt.ylim(-50, self.size + 50)

        ######### BS  #############
        plt.scatter(0,0, label = 'Starting Position of UAV', marker = ',', color = 'g',linewidths=1,edgecolors='black',s=100)
        ######### HAP #############
        # plt.scatter(self.hap_location[0,0],self.hap_location[1,0], label = 'HAP with IRS', marker = '*', color = 'y',linewidths=1,edgecolors='black',s=200)

        # plt.scatter(self.users_location[0,:],self.users_location[1,:], marker = 'o', color = 'c')
        plt.scatter(self.uavs_location[0,0],self.uavs_location[1,0], label = 'UAV0', marker = ',', color = 'r',linewidths=1,edgecolors='black')

        for i in range(self.satisfied_users.shape[0]):
            # UAV0
            if d_UAV[0,i] <= self.UAV_coverage and self.satisfied_users[i] == 0:
                plt.scatter(self.users_location[0,i],self.users_location[1,i], marker = '^', color = 'r',s=10)
            elif d_UAV[0,i] <= self.UAV_coverage and self.satisfied_users[i] == 1:
                plt.scatter(self.users_location[0,i],self.users_location[1,i], marker = 'o', color = 'r',s=10,linewidths=1,edgecolors='black')
            else:
                plt.scatter(self.users_location[0,i],self.users_location[1,i], marker = '^', color = 'gray',s=10)

        plt.scatter(self.UAV0_behavior[0,:],self.UAV0_behavior[1,:], color = 'r', s=1)
        plt.xlabel('x(m)')
        plt.ylabel('y(m)')
        plt.title('AI-assisted UAV Placement')
        plt.legend()
        plt.savefig("result.png")
        # plt.show()
        plt.close()


    def reset(self):

        ############################ Reset each episode ################################
        self.uavs_location = np.zeros((2, self.uavs))
        self.users_location = np.clip(np.random.normal(loc=1000, scale=200, size=(2, self.users)),0,1999)
        self.satisfied_users = np.zeros(self.users)
        self.UAV0_behavior = np.zeros((2, self.max_step))
        self.step_ = 0
        self.heatmap_users = np.zeros((self.grid_num,self.grid_num))
        self.P_UAV = 7

        ############################### Reset User Mobility ############################
        self.s_markov = np.zeros(self.users)
        self.d_markov = np.zeros(self.users)
        self.random_user_list = random.sample(list(range(self.users)), int(self.user_moving_percent*self.users))
        ################################################################################

        O_UAV0 = np.concatenate((self.uavs_location[:,0],np.reshape(self.heatmap_users,self.grid_num**2)))

        if self.test == True:
            return O_UAV0, self.regime, self.wd1
        return O_UAV0

