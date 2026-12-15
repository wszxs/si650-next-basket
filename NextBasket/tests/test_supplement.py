from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo import Engine,np
from web_demo import render
from demo import METHODS
from analysis_rankings import mean_cosine,history_group

class SupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine()

    def test_archived_examples(self):
        for alias,c in self.e.examples.iterrows():
            for method in ('semantic','repurchase'):
                rows,record,h=self.e.run(alias,method=method,replay=True)
                ids=[r['product_id'] for r in rows]
                self.assertEqual(len(h),c.history_baskets)
                self.assertAlmostEqual(self.e.metrics(rows,record)['ndcg_at_10'],c[method+'_ndcg10'],places=10)
                self.assertEqual(record['date'],c.date)
                self.assertIn(c.focal_id,record['target'])
                rank=c[method+'_rank']
                if np.isnan(rank):self.assertNotIn(c.focal_id,ids)
                else:self.assertEqual(ids[int(rank)-1],c.focal_id)

    def test_random(self):
        k=self.e.choose()
        live,record,h=self.e.run(k,method='repurchase')
        saved=self.e.run(k,method='repurchase',replay=True)[0]
        self.assertEqual(live,saved)
        self.assertEqual(len(h),record['history_baskets'])
        for bad in ('R-1','R9999','V11','not-a-case'):
            with self.assertRaises(ValueError):self.e.run(bad)

    def test_web(self):
        for params in ({'case':'V01','model':'semantic','compare':'repurchase','mode':'saved'},
                       {'pick':'random'}, {'case':'A2','mode':'saved'}):
            page=render(self.e,METHODS,params)
            self.assertIn('nDCG@10',page)
            self.assertIn('last three baskets',page)
            self.assertIn('Recall@20',page)
            self.assertEqual(page.count('<tr class='),20)
        page=render(self.e,METHODS,{'case':'custom','history':'85099C'})
        self.assertNotIn('nDCG@10',page)
        self.assertNotIn('Recall@20',page)
        self.assertIn('85099C',page)

    def test_metrics(self):
        self.assertEqual([history_group(i) for i in (1,2,3,4,9,10)],['1','2-3','2-3','4-9','4-9','10+'])
        x=np.random.default_rng(650).normal(size=(20,7))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        self.assertAlmostEqual(mean_cosine(x),np.mean((x@x.T)[np.triu_indices(20,1)]))
