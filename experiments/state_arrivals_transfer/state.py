"""Exact incumbent-policy projection, followed by conservative Q-learning."""
import numpy as np
from agents.q_learning import QLearningAgent
from experiments.state_arrivals.state import Agent as ArrivalAgent,Environment,encode


class Agent(ArrivalAgent):
    def update(self,state,action,reward,next_state,done):
        index=self.state_index(state)
        self.alpha=max(.002,.01/np.sqrt(1+self.visits[index,action]/50))
        QLearningAgent.update(self,state,action,reward,next_state,done)
        self.visits[index,action]+=1
