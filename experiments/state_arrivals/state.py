"""Observable rolling entry rates extend the existing 60-state observation."""
from collections import deque
from unittest.mock import patch
import numpy as np
import traci.constants as tc
from agents.q_learning import QLearningAgent
from environment.environment import SUMOEnvironment
from experiments.state60.state import Environment as PreviousEnvironment,encode as encode_queue

ARRIVAL_VOLUME_EDGES=(1800.,3000.)
ARRIVAL_IMBALANCE_EDGE=.15


def encode(queues,previous_plan,ns_rate,ew_rate):
    if any(not np.isfinite(x) or x<0 for x in (ns_rate,ew_rate)):raise ValueError('Invalid measured arrival rate.')
    old=encode_queue(queues,previous_plan)
    total=ns_rate+ew_rate
    imbalance=(ns_rate-ew_rate)/total if total else 0.
    volume=sum(total>=edge for edge in ARRIVAL_VOLUME_EDGES)
    direction=0 if imbalance<-.15 else 2 if imbalance>.15 else 1
    return (*old,volume,direction)


class Agent(QLearningAgent):
    N_STATES=540

    def __init__(self,seed=None):
        super().__init__(seed)
        self.visits=np.zeros((540,3),dtype=np.int64)

    @staticmethod
    def state_index(state):
        if len(state)!=5:raise ValueError('Expected five state components.')
        c,q,p,v,a=state
        if not all(isinstance(x,(int,np.integer)) for x in state) or not(0<=c<4 and 0<=q<5 and 0<=p<3 and 0<=v<3 and 0<=a<3):
            raise ValueError('State outside the 4x5x3x3x3 space.')
        return (((c*5+q)*3+p)*3+v)*3+a

    def update(self,state,action,reward,next_state,done):
        index=self.state_index(state)
        self.alpha=max(.005,.05/np.sqrt(1+self.visits[index,action]/50))
        super().update(state,action,reward,next_state,done)
        self.visits[index,action]+=1

    def load(self,path):
        table=np.load(path,allow_pickle=False).astype(float)
        if table.shape!=(540,3) or not np.isfinite(table).all():raise ValueError('Expected a finite 540x3 table.')
        self.q_table=table


class Environment(PreviousEnvironment):
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self._connection.simulation.subscribe([tc.VAR_DEPARTED_VEHICLES_NUMBER,tc.VAR_ARRIVED_VEHICLES_NUMBER,
            tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER,tc.VAR_DEPARTED_VEHICLES_IDS])
        self.edge_pair={lane.rsplit('_',1)[0]:int(direction in ('east','west'))
            for direction,lanes in self.approach_lanes.items() for lane in lanes}
        self.arrival_history=deque(maxlen=3)
        self.cycle_entries=[0,0];self.total_entries=[0,0];self.arrival_rates=(0.,0.)
        self.state=encode((0.,)*4,0,0.,0.)
        return self.state

    def _queues(self):
        self._simulation_values=self._connection.simulation.getSubscriptionResults()
        self.teleports+=self._simulation_values[tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER]
        for vehicle in self._simulation_values[tc.VAR_DEPARTED_VEHICLES_IDS]:
            edge=self._connection.vehicle.getRoadID(vehicle)
            pair=self.edge_pair[edge]
            self.cycle_entries[pair]+=1;self.total_entries[pair]+=1
        lanes=self._connection.lane.getAllSubscriptionResults()
        return tuple(sum(lanes[lane][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for lane in self.approach_lanes[d]) for d in self.APPROACHES)

    def _state(self,queues):
        self.arrival_history.append(tuple(self.cycle_entries))
        seconds=100*len(self.arrival_history)
        self.arrival_rates=tuple(sum(c[i] for c in self.arrival_history)*3600/seconds for i in (0,1))
        self.cycle_entries=[0,0]
        return encode(queues,self.previous_plan,*self.arrival_rates)

    def step(self,action):
        self.previous_plan=action
        sim=self._connection.simulation
        with patch.object(sim,'getDepartedNumber',lambda:self._simulation_values[tc.VAR_DEPARTED_VEHICLES_NUMBER]),patch.object(sim,'getArrivedNumber',lambda:self._simulation_values[tc.VAR_ARRIVED_VEHICLES_NUMBER]):
            state,reward,done,info=SUMOEnvironment.step(self,action)
        assert sum(self.total_entries)==info['total_departed']
        info.update(arrival_ns_per_hour=self.arrival_rates[0],arrival_ew_per_hour=self.arrival_rates[1],
                    observed_ns_entries=self.total_entries[0],observed_ew_entries=self.total_entries[1])
        return state,reward,done,info
