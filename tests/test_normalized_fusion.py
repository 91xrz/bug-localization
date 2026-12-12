import itertools
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bug_localization.normalized_fusion import evaluate_grid,rank,weights,minmax
from bug_localization.coefficient_search import metric


class NormalizedFusionTests(unittest.TestCase):
    def case(self):
        rng=np.random.default_rng(25);paths=[f'f{i}' for i in range(70)]
        def ranking(ps):return [{'file_path':p,'rank':i+1,'score':float(70-i)} for i,p in enumerate(ps)]
        return {'status':'ok','a':ranking(paths),'b':ranking(paths[::-1]),
            'anchor':dict(zip(paths,rng.choice([0,.5,1],70))),
            'max':dict(zip(paths,rng.integers(-5,6,70).astype(float))),
            'joint':dict(zip(paths,rng.integers(-10,3,70).astype(float)))}

    def test_grid_matches_scalar_with_pool_changes_and_missing_gold(self):
        case=self.case();ab=list(itertools.product([0,.5,1],[0,.5,2]));c=list(itertools.product([0,.25,1],[0,1/3,.5,1]))
        gold={'f0','f68','outside'};v,av=evaluate_grid(case,gold,ab,c)
        for i,x in enumerate(ab):
            for j,y in enumerate(c):
                order,pool=rank(case,x+y)
                np.testing.assert_allclose(v[i*len(c)+j],metric(order,gold),atol=1e-12,rtol=0)
                np.testing.assert_allclose(av[i],metric(pool,gold),atol=1e-12,rtol=0)

    def test_positive_affine_logit_changes_leave_normalized_rankings_identical(self):
        case=self.case();modified=case|{'max':{p:3*v+17 for p,v in case['max'].items()},
                                      'joint':{p:.5*v-9 for p,v in case['joint'].items()}}
        for coeff in ((.5,.5,.25,.4),(.25,2,.75,.8),(0,0,1,0)):
            self.assertEqual(rank(case,coeff),rank(modified,coeff))

    def test_weights_are_convex_and_constant_signal_is_zero(self):
        for coeff in ((.5,.5,.25,.4),(1,2,1,1),(0,0,0,0)):
            for group in weights(coeff).values():
                self.assertTrue(all(0<=v<=1 for v in group));self.assertAlmostEqual(sum(group),1)
        self.assertFalse(minmax([4,4]).any())
        case=self.case();case['max']=dict.fromkeys(case['max'],3.);case['joint']=dict.fromkeys(case['joint'],-1.)
        order,_=rank(case,(.5,.5,.5,.5));self.assertEqual(len(order),50)


if __name__=='__main__':unittest.main()
