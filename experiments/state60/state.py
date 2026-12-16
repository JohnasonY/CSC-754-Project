"""Whole-intersection congestion, directional imbalance and previous timing plan."""
import numpy as np
from agents.q_learning import QLearningAgent
from train_multidemand import Environment as OriginalEnvironment

# Calibrated on development cycle observations, before fresh training.
CONGESTION_EDGES = (10.0, 18.0, 30.0)
IMBALANCE_EDGES = (-0.3, -0.1, 0.1, 0.3)


def encode(queues, previous_plan):
    if len(queues)!=4 or any(not np.isfinite(q) or q<0 for q in queues):
        raise ValueError('Expected four finite, nonnegative approach averages.')
    if previous_plan not in (0,1,2): raise ValueError('Unknown previous timing plan.')
    total=sum(queues)
    pressure=(queues[0]+queues[1]-queues[2]-queues[3])/total if total else 0.0
    congestion=sum(total>=edge for edge in CONGESTION_EDGES)
    # Symmetric boundaries: exact +/-0.1 is balanced; +/-0.3 is weakly biased.
    imbalance=(0 if pressure < -.3 else 1 if pressure < -.1 else
               2 if pressure <= .1 else 3 if pressure <= .3 else 4)
    return congestion,imbalance,previous_plan


class Agent(QLearningAgent):
    N_STATES=60

    @staticmethod
    def state_index(state):
        if len(state)!=3: raise ValueError('Expected congestion, imbalance, previous plan.')
        congestion,imbalance,previous=state
        if not (0<=congestion<4 and 0<=imbalance<5 and 0<=previous<3):
            raise ValueError('State outside the 4x5x3 space.')
        return 15*congestion+3*imbalance+previous

    def load(self,path):
        table=np.load(path,allow_pickle=False).astype(float)
        if table.shape!=(60,3) or not np.isfinite(table).all():
            raise ValueError('This experiment requires a finite 60x3 Q-table.')
        self.q_table=table


class Environment(OriginalEnvironment):
    def _state(self,queues):
        return encode(queues,self.previous_plan)

    def reset(self,*args,**kwargs):
        self.previous_plan=0
        super().reset(*args,**kwargs)
        self.state=encode((0.,0.,0.,0.),0)
        return self.state

    def step(self,action):
        self.previous_plan=action
        return super().step(action)
