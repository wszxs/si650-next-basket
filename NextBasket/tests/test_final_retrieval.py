from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from final_retrieval import (history_scores, top_indices, exact_log_scores, group_recall,
                             catalog_predictions, CodeGenerator, torch, np)
from select_retrieval import labels, metrics
from evaluation import evaluate_recommendation, scored_ranking
from discovery_slots import reserve


class RetrievalTest(unittest.TestCase):
    def test_discovery_slots_keep_top_ten(self):
        ranked = list(range(20))
        seen = set(range(19))
        new = [19,20,21,22]
        self.assertEqual(reserve(ranked,new,seen,0),ranked)
        self.assertEqual(reserve(ranked,new,seen,1),ranked)
        self.assertEqual(reserve(ranked,new,seen,3),list(range(17))+[19,20,21])
        self.assertEqual(reserve(ranked,new,set(),4),ranked)

    def test_catalog_scores_match_exhaustive_beam(self):
        torch.set_num_threads(2)
        torch.manual_seed(650)
        codes = np.array([[1,0,0],[0,1,1],[0,1,0],[0,0,0],[1,1,0]])
        model = CodeGenerator(5,codes).eval()
        device = torch.device('cpu')
        rows = [dict(history=[[0,4],[1]],targets=[]),dict(history=[[2,3]],targets=[])]
        from neural_recommendation import collate
        ids,values = model.generate(collate(rows,device)['history'],beam_width=20)
        exact = exact_log_scores(model,rows,device)
        np.testing.assert_allclose(np.take_along_axis(exact,ids.numpy()-1,axis=1),values.numpy(),atol=2e-6)

    def test_history_unknown_and_age(self):
        row = dict(history=[[0,0,2],[1,2],[1]])
        expected = [[1.5,0.75,0.0]]
        np.testing.assert_allclose(np.expm1(history_scores([row],3,0.5)),expected)

    def test_lexical_ties_and_cutoff(self):
        scores = np.array([[1.,2.,3.,3.,2.],[1.,1.,2.,2.,3.]])
        np.testing.assert_array_equal(top_indices(scores,3),[[2,3,1],[4,2,3]])

    def test_grid_and_shared_evaluator_agree(self):
        products=[str(x) for x in range(100,131)]
        scores=np.random.default_rng(2).integers(0,5,(4,len(products))).astype(float)
        truth={'a':{'105','101','222'},'b':{'222'},'c':set(products),'d':{'107'}}
        rows=[dict(sample_id=k) for k in truth]
        fast=metrics(scores,labels(products,rows,truth))
        result=evaluate_recommendation(truth,catalog_predictions(scores,rows,products),products)
        for k,v in result['metrics'].items():
            self.assertAlmostEqual(v,fast[k])

    def test_group_definition_uses_full_history(self):
        rows=[dict(sample_id='x',full=[[1],[2]],history=[[2]]),dict(sample_id='y',full=[[2]],history=[[2]])]
        actual=group_recall({'x':{'a','c','z'},'y':{'b'}},
                            {'x':scored_ranking(['a']),'y':scored_ranking(['a'])},list('abc'),rows)
        self.assertEqual(actual,{'repeat_recall_at_20':0.5,'new_to_user_recall_at_20':0.0})


if __name__=='__main__':
    unittest.main()
