"""State meaning, indexing, and cycle-history regression checks."""
import itertools
import unittest
import config
from experiments.state60.state import Agent,Environment,encode
from train_multidemand import Environment as QueueEnvironment


class State60Tests(unittest.TestCase):
    def test_complete_state_space(self):
        states=itertools.product(range(4),range(5),range(3))
        self.assertEqual([Agent.state_index(s) for s in states],list(range(60)))
        self.assertEqual(Agent().q_table.shape,(60,3))
        with self.assertRaises(ValueError): Agent.state_index((0,5,0))

    def test_direction_and_congestion(self):
        self.assertEqual(encode((0,0,0,0),0),(0,2,0))
        self.assertEqual(encode((8,7,3,2),1),(2,4,1))
        self.assertEqual(encode((3,2,8,7),2),(2,0,2))
        self.assertEqual(encode((10,10,10,10),0),(3,2,0))
        self.assertEqual(encode((2.5,2.5,2.5,2.5),0),(1,2,0))

    def test_cumulative_update_highest_state(self):
        agent=Agent();agent.update((3,4,2),1,-10,None,True)
        self.assertEqual(agent.q_table[59,1],-1)

    def test_history_and_measurement_equivalence(self):
        recordings=[]
        for cls in (QueueEnvironment,Environment):
            env=cls()
            try:
                state=env.reset(config.SCENARIOS['balanced'],4321)
                if cls is Environment: self.assertEqual(state,(0,2,0))
                records=[]
                for action in (2,1,0):
                    before=state
                    state,reward,_,info=env.step(action)
                    if cls is Environment:
                        self.assertEqual(state[2],action)
                        self.assertEqual(info['state'],before)
                    records.append((reward,info['queue_samples'],info['total_arrived'],info['total_departed']))
                recordings.append(records)
            finally:env.close()
        self.assertEqual(recordings[0],recordings[1])


if __name__=='__main__':unittest.main()
