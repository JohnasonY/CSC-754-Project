"""State compatibility and demand allocation checks for the fresh experiment."""
import itertools
import unittest
import numpy as np
from agents.q_learning import QLearningAgent
from train_multidemand import Agent, Environment, allocate


class MultiDemandTests(unittest.TestCase):
    def test_new_state_space_and_legacy_compatibility(self):
        self.assertEqual([Agent.state_index(s) for s in itertools.product(range(4),repeat=4)],list(range(256)))
        self.assertEqual(Agent().q_table.shape,(256,3))
        self.assertEqual(QLearningAgent().q_table.shape,(81,3))
        self.assertEqual(Environment._state((1.49,1.5,3.5,5.5)),(0,1,2,3))
        with self.assertRaises(ValueError): Agent.state_index((4,0,0,0))

    def test_highest_state_update_does_not_alias_lower_states(self):
        agent=Agent(); agent.update((3,3,3,3),2,-10,None,True)
        self.assertEqual(agent.q_table[255,2],-1)
        self.assertEqual(np.count_nonzero(agent.q_table),1)
        self.assertTrue(np.all(agent.q_table[:255]==0))

    def test_integer_demand_conservation(self):
        for total in (1200,2400,3600):
            for shares in ((.25,)*4,(.35,.35,.15,.15),(.15,.15,.35,.35)):
                counts=allocate(total,shares)
                self.assertEqual(sum(counts),total)
                self.assertTrue(all(abs(n-total*s)<1 for n,s in zip(counts,shares)))


if __name__=='__main__': unittest.main()
