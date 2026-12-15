from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from stage3_common import *
from neural_recommendation import BasketSASRec,CodeGenerator,collate
import unittest

class NeuralTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(650);torch.set_num_threads(2)
        self.device=torch.device('cpu')
        self.codes=np.array([[0,0,0],[0,0,1],[0,1,0],[1,0,0],[1,1,0]])
        self.rows=[{'history':[[1,2],[3]],'targets':[2,4]}, {'history':[[0,5]],'targets':[1]}]

    def test_basket_order_invariance(self):
        model=BasketSASRec(5).eval()
        first=collate(self.rows,self.device)
        permuted=[{'history':[[2,1],[3]],'targets':[2,4]},self.rows[1]]
        second=collate(permuted,self.device)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.scores(*first['history']),model.scores(*second['history']),atol=1e-6))

    def test_sasrec_causal_mask(self):
        model=BasketSASRec(5).eval()
        first=collate([{'history':[[1],[2]],'targets':[3]}],self.device)
        second=collate([{'history':[[1],[5]],'targets':[3]}],self.device)
        a,_=model.history(*first['history']);b,_=model.history(*second['history'])
        self.assertTrue(torch.allclose(a[:,0],b[:,0],atol=1e-6))

    def test_generator_valid_unique_and_exhaustive_scores(self):
        model=CodeGenerator(5,self.codes).eval();batch=collate(self.rows,self.device)
        ids,scores=model.generate(batch['history'],beam_width=20)
        self.assertEqual(ids.shape,(2,5))
        self.assertTrue(all(set(x.tolist())=={1,2,3,4,5} for x in ids))
        memory,pad=model.history(*batch['history'])
        for i in range(2):
            mem=memory[i:i+1].expand(5,-1,-1);padding=pad[i:i+1].expand(5,-1)
            codes=torch.tensor(self.codes)
            out=model.decode(mem,padding,codes[:,:2])
            exhaustive=sum(torch.nn.functional.log_softmax(model.heads[j](out[:,j]),dim=-1)
                [torch.arange(5),codes[:,j]] for j in range(3))
            self.assertTrue(torch.allclose(scores[i],exhaustive[ids[i]-1],atol=2e-6))

    def test_unknown_and_padding_differ(self):
        model=CodeGenerator(5,self.codes).eval()
        batch=collate([{'history':[[0]],'targets':[1]}],self.device)
        _,pad=model.history(*batch['history'])
        self.assertFalse(pad[0,0]);self.assertTrue(pad[0,1:].all())

    def test_finite_backward_both_models(self):
        batch=collate(self.rows,self.device)
        for model in [BasketSASRec(5),CodeGenerator(5,self.codes)]:
            loss=model.loss(batch);self.assertTrue(torch.isfinite(loss));loss.backward()
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))

    def test_sasrec_multitarget_weighting(self):
        model=BasketSASRec(5).eval();batch=collate(self.rows,self.device)
        lp=torch.nn.functional.log_softmax(model.scores(*batch['history']),dim=-1)
        expected=((-lp[0,1]-lp[0,3])/2-lp[1,0])/2
        self.assertTrue(torch.allclose(model.loss(batch),expected,atol=1e-6))

if __name__=='__main__':
    tests=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    dump(REPORT/'neural_tests.json',{'tests_run':result.testsRun,'errors':len(result.errors),
        'failures':len(result.failures),'passed':result.wasSuccessful()})
    sys.exit(not result.wasSuccessful())
