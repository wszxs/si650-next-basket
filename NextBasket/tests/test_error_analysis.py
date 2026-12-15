import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_final_errors import attributes, stats_for_row, quota_audit, np
from check_adaptive_slot import swap_candidates
from check_older_history import older_frequencies


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.r=dict(customer='customer',history=[{'a'}]+[{'b'}]*20,seen={'a','b'},recent={'b'},
                    target={'a','b','c','outside'},pos={'a','b','c'},repeat={'a','b'},new={'c'})

    def test_full_history_and_unknown_target(self):
        result=stats_for_row(self.r,['c','a'])
        self.assertEqual(result['repeat_recall_at_20'],.5)
        self.assertEqual(result['new_to_user_recall_at_20'],1)
        self.assertEqual(result['recall_at_20'],2/3)
        self.assertEqual(result['old_repeat_hits'],1)
        self.assertEqual(result['recent_repeat_hits'],0)
        self.assertEqual(attributes(self.r)['history_bin'],'21+')

    def test_empty_subgroup_is_missing(self):
        r=dict(self.r,pos={'a'},new=set(),repeat={'a'})
        self.assertTrue(np.isnan(stats_for_row(r,['x'])['new_to_user_recall_at_20']))
        self.assertEqual(attributes(r)['composition'],'repeat_only')

    def test_quota_changes_only_last_position(self):
        baseline=list(range(20))
        altered=baseline[:-1]+[20]
        for target,expected in [({19},'loss'),({20},'gain'),({19,20},'both_hit'),({21},'neither_hit')]:
            self.assertEqual(quota_audit(baseline,altered,dict(seen=set(baseline),pos=target)),expected)
        self.assertRaises(ValueError,quota_audit,baseline,altered[::-1],dict(seen=set(baseline),pos={20}))

    def test_quota_no_swap_if_novel_item_already_present(self):
        a=list(range(20))
        self.assertEqual(quota_audit(a,a,dict(seen=set(range(19)),pos={2})),'unchanged')
        self.assertIsNone(swap_candidates(np.arange(25,dtype=float),set(range(19)),a)[0])

    def test_margin_uses_top_unseen_and_stable_tie(self):
        scores=np.array([.9,.7,.6,.6,.5])
        item,gap=swap_candidates(scores,{0,1},[0,1])
        self.assertEqual(item,2)
        self.assertAlmostEqual(gap,.1)

    def test_older_counts_exclude_recent_and_unknown(self):
        rows=[dict(full=[[1,2,0],[2,3],[3]],history=[[3]]),dict(full=[[1]],history=[[1]])]
        np.testing.assert_allclose(older_frequencies(rows,3),np.log1p([[1,2,0],[0,0,0]]),atol=1e-6)


if __name__=='__main__':
    unittest.main()
