from collections import deque
import random

class ReplayMemory():

    # create a FIFO deque to store the experience replay memory 
    def __init__(self,maxlen,seed=None):
        self.memory=deque([],maxlen=maxlen)
        if seed is not None:
            random.seed(seed)

    def append(self,new_exp):
        self.memory.append(new_exp)

    def sample(self,sample_size):
        return random.sample(self.memory,sample_size)

    
    # current buffer size 
    def __len__(self):# private method to get the length of the memory
        return len(self.memory)