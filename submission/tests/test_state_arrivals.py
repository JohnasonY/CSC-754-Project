"""Observable arrivals and hard protection must be correct before training."""
import itertools
import unittest
import config
from experiments.state_arrivals.state import Agent,Environment,encode
from experiments.state60.state import Environment as PreviousEnvironment
from experiments.state_arrivals.selection import assess,selection_key,PROTECTED


class ArrivalStateTests(unittest.TestCase):
    def test_index_space_and_arrival_categories(self):
        states=itertools.product(range(4),range(5),range(3),range(3),range(3))
        self.assertEqual([Agent.state_index(s) for s in states],list(range(540)))
        self.assertEqual(encode((0,)*4,0,0,0),(0,2,0,0,1))
        self.assertEqual(encode((5,)*4,1,2520,1080)[-2:],(2,2))
        self.assertEqual(encode((5,)*4,2,1080,2520)[-2:],(2,0))
        with self.assertRaises(ValueError):Agent.state_index((0,0,0,3,0))

    def test_learning_rate_and_visits(self):
        a=Agent();state=(3,4,2,2,2)
        a.update(state,2,-10,None,True)
        self.assertEqual(a.q_table[539,2],-.5)
        self.assertEqual(a.visits[539,2],1)
        for _ in range(100):a.update(state,2,-10,None,True)
        self.assertLess(a.alpha,.05)

    def test_physics_and_causal_rolling_window(self):
        records=[]
        for cls in (PreviousEnvironment,Environment):
            env=cls()
            try:
                env.reset(config.SCENARIOS['balanced'],4321);series=[]
                for action in (0,1,2,0):
                    state,reward,_,info=env.step(action)
                    series.append((reward,info['queue_samples'],info['total_departed'],info['total_arrived']))
                    if cls is Environment:
                        self.assertEqual(sum(env.total_entries),info['total_departed'])
                        self.assertLessEqual(len(env.arrival_history),3)
                        expected=tuple(sum(c[i] for c in env.arrival_history)*36/len(env.arrival_history) for i in (0,1))
                        self.assertEqual(env.arrival_rates,expected)
                        self.assertEqual(state[2],action)
                records.append(series)
            finally:env.close()
        self.assertEqual(records[0],records[1])


class ProtectionTests(unittest.TestCase):
    def rows(self):
        rows=[dict(demand=d,scenario=s,average_queue=10.,completed_trips=100) for d in (1200,2400,3600) for s in config.SCENARIOS]
        baseline=[dict(r) for r in rows]
        incumbent={(r['demand'],r['scenario']):10. for r in rows}
        return rows,baseline,incumbent

    def test_any_protected_regression_rejects(self):
        rows,b,i=self.rows()
        for r in rows:r['average_queue']=5.
        next(r for r in rows if (r['demand'],r['scenario']) in PROTECTED)['average_queue']=10.001
        score,_=assess(rows,b,i)
        self.assertFalse(score['accepted']);self.assertEqual(score['protected_violations'],1)

    def test_no_improvement_is_not_accepted(self):
        r,b,i=self.rows();score,_=assess(r,b,i)
        self.assertTrue(score['protected_pass']);self.assertFalse(score['accepted'])

    def test_other_six_and_acceptance_priority(self):
        r,b,i=self.rows();r[0]['average_queue']=9.
        good,_=assess(r,b,i);good['episode']=180
        self.assertTrue(good['accepted'])
        r[1]['average_queue']=11.
        bad,_=assess(r,b,i);bad['episode']=360
        self.assertFalse(bad['accepted'])
        self.assertLess(selection_key(good),selection_key(bad))


if __name__=='__main__':unittest.main()
