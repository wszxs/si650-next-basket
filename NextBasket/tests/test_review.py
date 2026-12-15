"""Offline checks of team review artifacts. No training or plotting dependencies."""
import json
from pathlib import Path
import re
import sys
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from review_tables import bootstrap,digest,OUTPUT,N,R

class ReviewTests(unittest.TestCase):
    def table(self,stem):
        return pd.read_csv(OUTPUT/'tables'/(stem+'.csv'))

    def test_cluster_resampling_keeps_baskets_together(self):
        options={'replicates':207,'seed':650}
        # Shopper A contributes two baskets. Shopper B contributes one.
        x=np.array([[1.,0.],[1.,0.],[0.,1.]])
        y=bootstrap(x,['a','a','b'],options)
        np.testing.assert_allclose(y.sum(axis=1),1)
        np.testing.assert_allclose(np.unique(y[:,0]),[0,2/3,1])
        np.testing.assert_array_equal(y,bootstrap(x,['a','a','b'],options))

    def test_tables_and_relative_links(self):
        review=OUTPUT/'README.md'
        for p in [review,*OUTPUT.glob('tables/*.md')]:
            for url in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
                name=url.split('#')[0]
                if name:
                    self.assertTrue((p.parent/name).is_file(),(p,url))
        manifest=json.loads((OUTPUT/'review_manifest.json').read_text())
        self.assertEqual((len(manifest['figures']),len(manifest['table_rows'])),(6,9))
        for rel,h in manifest['output_sha256'].items():
            self.assertEqual(digest(ROOT/rel),h,rel)
        for stem,count in manifest['table_rows'].items():
            self.assertEqual(count,len(self.table(stem)))

    def test_customer_intervals(self):
        scores=self.table('T3a_test').set_index('method')
        pairs=self.table('T3b_contrasts')
        self.assertEqual((len(scores),len(pairs)),(13,22))
        for metric in [N,R]:
            self.assertTrue(scores[metric].between(scores[metric+'_low'],scores[metric+'_high']).all())
        for row in pairs.itertuples():
            self.assertAlmostEqual(scores.loc[row.method,row.metric]-scores.loc[row.reference,row.metric],row.delta)
            self.assertEqual(row.marker, 'all tied' if row.ties==scores.loc[row.method,'eligible_baskets'] else
                             'higher' if row.ci_lower>0 else 'lower' if row.ci_upper<0 else 'inconclusive')

    def test_anchors(self):
        seed=self.table('T4c_seeds')
        values=seed[['seed650','seed651','seed652']]
        np.testing.assert_allclose(values.mean(axis=1),seed['mean'])
        np.testing.assert_allclose(values.std(axis=1,ddof=1),seed.sample_sd)
        windows=self.table('T4a_windows')
        np.testing.assert_allclose(windows.left-windows.right,windows.delta)
        times=self.table('T5_cost')
        self.assertEqual(len(times),11)
        self.assertEqual(times.interrupted.sum(),2)
        self.assertEqual(len(self.table('T2_validation')),17)

    def test_common_misses(self):
        x=pd.read_csv(OUTPUT/'analysis/common_misses.csv')
        self.assertTrue((x.groupby('split').common_exact_misses.nunique()==1).all())
        np.testing.assert_allclose(x.first_token_rate,x.same_first_token/x.common_exact_misses)
        np.testing.assert_allclose(x.two_token_rate,x.same_two_tokens/x.common_exact_misses)
        self.assertTrue((x.same_first_token>=x.same_two_tokens).all())

if __name__=='__main__':
    unittest.main()
