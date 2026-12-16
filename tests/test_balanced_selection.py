"""Selection must protect the weakest scenario rather than the pooled mean."""
import unittest
from experiments.state60_balanced.training import score_checkpoint
from experiments.state60_balanced.state import Agent


class BalancedSelectionTests(unittest.TestCase):
    def make_rows(self,changes):
        rows=[];baseline=[]
        for i,(demand,scenario) in enumerate((d,s) for d in (1200,2400,3600) for s in ('balanced','ns_heavy','ew_heavy')):
            baseline.append(dict(demand=demand,scenario=scenario,average_queue=10.,completed_trips=100))
            rows.append(dict(demand=demand,scenario=scenario,average_queue=10*(1+changes[i]/100),completed_trips=100))
        return rows,baseline

    def test_one_large_gain_cannot_hide_regression(self):
        rows,baseline=self.make_rows([-75,5,5,5,5,5,5,5,5])
        score,_=score_checkpoint(rows,baseline)
        self.assertAlmostEqual(score['worst_queue_change_percent'],5)
        self.assertEqual(score['improved_scenarios'],1)
        self.assertFalse(score['all_nine_improved'])

    def test_all_groups_must_improve_strictly(self):
        rows,baseline=self.make_rows([-1]*9)
        score,_=score_checkpoint(rows,baseline)
        self.assertTrue(score['all_nine_improved'])
        self.assertAlmostEqual(score['worst_queue_change_percent'],-1)
        rows,baseline=self.make_rows([-1]*8+[0])
        score,_=score_checkpoint(rows,baseline)
        self.assertFalse(score['all_nine_improved'])

    def test_encoder_is_unchanged(self):
        from experiments.state60_balanced.state import encode
        from experiments.state60.state import encode as previous_encode
        for queues in ((0,0,0,0),(3,2,8,7),(10,10,10,10)):
            for plan in (0,1,2):self.assertEqual(encode(queues,plan),previous_encode(queues,plan))
        self.assertEqual(Agent().q_table.shape,(60,3))


if __name__=='__main__':unittest.main()
