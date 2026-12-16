"""Seven real timing plans, seven previous-plan states, one Q-table."""
from unittest.mock import patch
import numpy as np
from agents.q_learning import QLearningAgent
from experiments.state_arrivals.state import Environment as ArrivalEnvironment,encode as arrival_encode

PLANS={0:(10,30,10,30),1:(10,40,10,20),2:(10,20,10,40),
       3:(10,32,10,28),4:(10,28,10,32),5:(10,35,10,25),6:(10,25,10,35)}
PREVIOUS_PRIOR=(0,1,2,0,0,1,2)


def encode(queues,previous_plan,ns_rate,ew_rate):
    if previous_plan not in PLANS:raise ValueError('Unknown previous plan.')
    old=arrival_encode(queues,PREVIOUS_PRIOR[previous_plan],ns_rate,ew_rate)
    return old[0],old[1],previous_plan,old[3],old[4]


class Agent(QLearningAgent):
    N_STATES=1260
    N_ACTIONS=7

    def __init__(self,seed=None):
        super().__init__(seed);self.visits=np.zeros((1260,7),dtype=np.int64)

    @staticmethod
    def state_index(state):
        if len(state)!=5:raise ValueError('Expected five state features.')
        c,q,p,v,a=state
        if not all(isinstance(x,(int,np.integer)) for x in state) or not(0<=c<4 and 0<=q<5 and 0<=p<7 and 0<=v<3 and 0<=a<3):raise ValueError('State outside 4x5x7x3x3 space.')
        return (((c*5+q)*7+p)*3+v)*3+a

    def update(self,state,action,reward,next_state,done):
        index=self.state_index(state);self.alpha=max(.002,.01/np.sqrt(1+self.visits[index,action]/50))
        super().update(state,action,reward,next_state,done);self.visits[index,action]+=1

    def load(self,path):
        a=np.load(path,allow_pickle=False).astype(float)
        if a.shape!=(1260,7) or not np.isfinite(a).all():raise ValueError('Expected a finite 1260x7 table.')
        self.q_table=a


def project(incumbent):
    if incumbent.shape!=(540,3):raise ValueError('Expected the qualified 540x3 incumbent.')
    from experiments.state_arrivals.state import Agent as OldAgent
    result=np.empty((1260,7),dtype=float)
    for c in range(4):
        for q in range(5):
            for p in range(7):
                for v in range(3):
                    for a in range(3):
                        old=incumbent[OldAgent.state_index((c,q,PREVIOUS_PRIOR[p],v,a))]
                        # Linear green-duration interpolation is an initialization
                        # heuristic, not a claim that returns vary linearly.
                        estimates=[.8*old[0]+.2*old[1],.8*old[0]+.2*old[2],.5*old[0]+.5*old[1],.5*old[0]+.5*old[2]]
                        row=Agent.state_index((c,q,p,v,a))
                        result[row,:3]=old
                        result[row,3:]=np.minimum(estimates,float(old.max())-.01)
    return result


class Environment(ArrivalEnvironment):
    def _state(self,queues):
        actual=self.previous_plan
        # Reuse causal sensor bookkeeping; retain the actual seven-way plan.
        self.previous_plan=PREVIOUS_PRIOR[actual]
        try:old=super()._state(queues)
        finally:self.previous_plan=actual
        return old[0],old[1],actual,old[3],old[4]

    def step(self,action):
        if action not in PLANS:raise ValueError('Unknown action.')
        with patch('environment.environment.TIMING_PLANS',PLANS):
            return super().step(action)
