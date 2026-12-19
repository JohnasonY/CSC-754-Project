"""Timing safety, prior-policy preservation and five-group protection."""
import itertools
import unittest
from unittest.mock import patch
import numpy as np
import config
from experiments.state_fine_actions.state import Agent,Environment,PLANS,project
from experiments.state_arrivals.state import Agent as OldAgent,Environment as OldEnvironment
from experiments.state_fine_actions.selection import assess,PROTECTED


class FineActionTests(unittest.TestCase):
    def test_state_space_and_projection(self):
        states=itertools.product(range(4),range(5),range(7),range(3),range(3))
        self.assertEqual([Agent.state_index(s) for s in states],list(range(1260)))
        old=np.random.default_rng(42).normal(size=(540,3));new=project(old)
        self.assertEqual(new.shape,(1260,7))
        for state in itertools.product(range(4),range(5),range(3),range(3),range(3)):
            before=old[OldAgent.state_index(state)];after=new[Agent.state_index(state)]
            self.assertTrue(np.array_equal(before,after[:3]))
            self.assertEqual(int(before.argmax()),int(after.argmax()))
            self.assertTrue(np.all(after[3:]<before.max()))

    def test_highest_state_and_action_update(self):
        a=Agent();a.update((3,4,6,2,2),6,-10,None,True)
        self.assertAlmostEqual(a.q_table[1259,6],-.1)
        self.assertEqual(a.visits[1259,6],1)

    def test_all_seven_timelines_and_history(self):
        env=Environment()
        try:
            state=env.reset(config.SCENARIOS['balanced'],4321)
            for action in PLANS:
                self.assertEqual(sum(PLANS[action])+20,100)
                observed=[];step=env._connection.simulationStep
                def capture():
                    observed.append(env._connection.trafficlight.getRedYellowGreenState(config.TRAFFIC_LIGHT_ID));step()
                previous=state
                with patch.object(env._connection,'simulationStep',capture):
                    state,reward,_,info=env.step(action)
                durations=[int(p.duration) for p in env._phases];durations[::3]=PLANS[action]
                expected=[p.state for p,n in zip(env._phases,durations) for _ in range(n)]
                self.assertEqual(observed,expected)
                self.assertEqual(state[2],action);self.assertEqual(info['state'],previous)
                self.assertAlmostEqual(reward,-sum(map(sum,info['queue_samples']))/100)
        finally:env.close()

    def test_original_actions_physics_unchanged(self):
        results=[]
        for cls in (OldEnvironment,Environment):
            env=cls()
            try:
                env.reset(config.SCENARIOS['balanced'],4321);rows=[]
                for action in (0,1,2):
                    _,r,_,info=env.step(action);rows.append((r,info['queue_samples'],info['total_arrived'],info['total_departed']))
                results.append(rows)
            finally:env.close()
        self.assertEqual(results[0],results[1])

    def test_five_groups_and_target_requirement(self):
        rows=[dict(demand=d,scenario=s,average_queue=10.,completed_trips=100) for d in (1200,2400,3600) for s in config.SCENARIOS]
        b=[dict(r) for r in rows];inc={(r['demand'],r['scenario']):10. for r in rows}
        self.assertEqual(len(PROTECTED),5)
        rows[0]['average_queue']=9.
        score,_=assess(rows,b,inc);self.assertTrue(score['accepted'])
        next(r for r in rows if (r['demand'],r['scenario'])==(2400,'ns_heavy'))['average_queue']=10.01
        score,_=assess(rows,b,inc);self.assertFalse(score['accepted']);self.assertEqual(score['protected_violations'],1)


if __name__=='__main__':unittest.main()
