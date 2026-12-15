"""Small deterministic checks for the additional analyses."""
import unittest
from stage1 import fill,recent_orders
from measures import discovery, paired, np, pd

class Controls(unittest.TestCase):
    def test_remove_seen_and_duplicate(self):
        self.assertEqual(fill(['x','y'],['y','z','z','a'],4),['x','y','z','a'])
        with self.assertRaises(ValueError):
            fill(['x'],['x','x'],2)

    def test_no_fill(self):
        self.assertEqual(fill(list(range(23)),iter([])),list(range(20)))

    def test_tie_and_exclusion(self):
        hist=[['very_old']]+[['c']]*19+[['a','b','b']]
        freq,decay,pop=recent_orders(hist,{'a':1,'b':2,'c':3},['c','b','a','d'],4)
        self.assertEqual(freq,['c','a','b','d'])
        self.assertEqual(decay,['c','a','b','d'])
        self.assertEqual(pop,['c','b','a','d'])

    def test_discovery_denominators(self):
        record=discovery({1,2,3},{1,4},{2,4})
        self.assertEqual(record['repeat_recall20'],0)
        self.assertEqual(record['explore_recall20'],.5)
        self.assertEqual(record['repeat_slot_ratio'],.5)
        self.assertEqual(record['explore_hr20'],1)
        self.assertTrue(np.isnan(discovery({1},{1},{1})['explore_hr20']))
        self.assertTrue(np.isnan(discovery({2},{1},{1})['repeat_recall20']))

    def test_paired_cluster_bootstrap(self):
        x=pd.DataFrame({'user':[0,0,1],'a':[1,1,0],'b':[np.nan,1,1]})
        y=x.copy()
        y[['a','b']]=x[['a','b']]*0
        a,b=paired(x,y,['a','b'],draws=201)
        self.assertAlmostEqual(a['delta'],2/3)
        self.assertEqual((a['low'],a['high']),(0,1))
        self.assertEqual((b['baskets'],b['low'],b['high']),(2,1,1))
        with self.assertRaises(AssertionError):
            paired(x,y.iloc[::-1],['a'])

if __name__=='__main__':
    unittest.main()
