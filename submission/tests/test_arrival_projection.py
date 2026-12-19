"""Projection must preserve the incumbent's entire greedy policy initially."""
import itertools
import unittest
import numpy as np
from experiments.state60.state import Agent as OldAgent
from experiments.state_arrivals_transfer.state import Agent


class ProjectionTests(unittest.TestCase):
    def test_all_arrival_substates_preserve_old_rows(self):
        old=np.arange(180,dtype=float).reshape(60,3)
        projected=np.repeat(old,9,axis=0)
        for c,q,p in itertools.product(range(4),range(5),range(3)):
            for v,a in itertools.product(range(3),range(3)):
                self.assertTrue(np.array_equal(projected[Agent.state_index((c,q,p,v,a))],old[OldAgent.state_index((c,q,p))]))

    def test_conservative_update_retains_a_separate_model(self):
        model=Agent();model.update((0,2,0,0,1),0,-1,None,True)
        self.assertEqual(model.visits.sum(),1)
        self.assertAlmostEqual(model.alpha,.01)


if __name__=='__main__':unittest.main()
