import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import random
import torch
import torch.nn as nn
import torch.optim as optim

if torch.backends.mps.is_available():
    device="mps"
elif torch.cuda.is_available():
    device="cuda"
else:
    device="cpu"

class Agent:


    def __init__(self, param_set):
        # Name of the config block, e.g. "flappybirdv0"
        self.param_set = param_set

        # Load the YAML file and pick only our config block
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)    # whole file -> dict
            params = all_param_set[param_set]    # inner dict for this config

        # Core learning parameters
        self.alpha = params["alpha"]             # learning rate
        self.gamma = params["gamma"]             # discount factor

        # Exploration (epsilon-greedy)
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        # Replay memory and batch size
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        # Stopping condition and target network sync
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn=nn.MSELoss() # mean squared error loss function
        self.optimizer=None # will be initialized later when we create the DQN  


    def run(self,is_training=True,render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states=env.observation_space.shape[0] # input dimension for our NN
        num_actions=env.action_space.n # output dimension for our NN

        policy_dqn=DQN(state_dim=num_states,action_dim=num_actions).to(device)
        

        if is_training:
            memory=ReplayMemory(maxLen=self.replay_memory_size )# now we pass a dynamic value instead of a fixed value 
            epsilon=self.epsilon_init

            target_dqn=DQN(state_dim=num_states,action_dim=num_actions).to(device)
            # copy the wt and bias values from policy=>target network
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps=0
            self.optimizer=optim.Adam(policy_dqn.parameters(),lr=self.alpha) # initialize the optimizer here, after we have created the policy_dqn  


        for episode in itertools.count():

            state, _ = env.reset()
            state=torch.tensor(state,dtype=torch.float32,device=device)
            episode_rewards=0
            terminated=False

            # each episode's code is written below
            while not terminated:
                if is_training and random.random()<epsilon:
                    action = env.action_space.sample()# explore
                    action=torch.tensor(action,dtype=torch.long,device=device)
                else:
                    with torch.no_grad():
                        action=policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax() #exploit
                # Next action:
                # (feed the observation to your agent here)
                

                # Processing:terminated=>done
                next_state, reward, terminated, _,_ = env.step(action.item())

                # create tensors
                reward=torch.tensor(reward,dtype=torch.float32,device=device)
                next_state=torch.tensor(next_state,dtype=torch.float32,device=device)


                if is_training:
                    memory.append((state,action,next_state,reward,terminated))
                    steps+=1

                state=next_state
                episode_rewards+=reward

            print(f"episode:{episode+1}, reward:{episode_rewards} & epsilon={epsilon}")


            if is_training:
                 # epsilon decay
                epsilon=max(self.epsilon_min,epsilon*self.epsilon_decay)

            if is_training and len(memory)>=self.mini_batch_size:
                #get sample
                mini_batch=memory.sample(self.mini_batch_size) 

                optimize(mini_batch,policy_dqn,target_dqn)

                #sync networks
                if steps>self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps=0 #reinitialize to 0 to start the same process

                
            

        #env.close()# because we want to indefinitely run the code

    #policy_dqn (or policy_net):	The network actively being trained and updated every step — this is what picks actions right now
    #target_dqn (or target_net):	A frozen, slightly-older copy of the policy network, used only to calculate stable target Q-values during training updates#
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # 1. Unpack: list of 32 tuples -> 5 separate tuples of 32 items each
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        # 2. Stack into batch tensors
        states = torch.stack(states)                 # [B, state_dim]
        next_states = torch.stack(next_states)       # [B, state_dim]
        actions = torch.stack(actions).long()        # [B]
        rewards = torch.stack(rewards).float()       # [B]
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)  # [B]

        # 3. Target Q values (answer key, no gradients)
        with torch.no_grad():
            next_q_values = target_dqn(next_states)          # [B, num_actions]
            best_next_q = next_q_values.max(dim=1)[0]        # [B]
            target_q = rewards + (1 - terminations) * self.gamma * best_next_q  # [B]

        # 4. Current Q values for the actions actually taken
        all_q = policy_dqn(states)                           # [B, num_actions]
        current_q = all_q.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

        # 5. Loss: average gap over the whole batch
        loss = self.loss_fn(current_q, target_q)

        # 6. Backpropagation: ONE update for the whole batch
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()