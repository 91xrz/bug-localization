"""Synthetic invariants for every ranking family, with no experimental assets."""
import unittest
from collections import Counter
import numpy as np
from bug_localization.rghr import Ranking, test_role as has_test_role, unit
from bug_localization.rghr_evidence import semantic, views, match, propagate
from bug_localization.rghr_ground import rewire
from bug_localization.lightweight_hypothesis import anchors, normalize, rank_variants


def fixture(n=64):
    paths=['tests/test_math.py']+[f'lib/{i}.py' for i in range(1,n)]
    a=[dict(file_path=p,rank=i+1,score=2-i/100) for i,p in enumerate(paths[::-1])]
    b=[dict(file_path=p,rank=i+1,score=1.9-i/150) for i,p in enumerate(paths)]
    symbols=[{'foo'} if i in (2,n-1) else set() for i in range(n)]
    orig={r['file_path'] for x in (a,b) for r in x[:50]}
    anchor=anchors('foo',{p:symbols[i] for i,p in enumerate(paths) if p in orig})[0]
    return dict(a=a,b=b,anchor=anchor),symbols


class TestRetrieval(unittest.TestCase):
    def test_roles_do_not_match_repository_name(self):
        self.assertFalse(has_test_role('pytest/pytest.py'))
        self.assertTrue(has_test_role('src/a/tests/sub/lib.py'))
        self.assertTrue(has_test_role('lib/foo_test.py'))

    def test_unchanged_ab_and_held_pool(self):
        source,s=fixture()
        r=Ranking(source,'foo',s)
        result=r.result()
        self.assertEqual(result['AB'],rank_variants(source['a'],source['b'],source['anchor'],[.5],[.5])['score_a0.5_e0.5'])
        self.assertEqual(r.result(r.h),result)
        self.assertEqual(r.result(r.bounded(r.head))['B'],result['B'])
        for _,v in r.role_controls({'calls':[(r.paths[0],'a',r.paths[1],'b',8)]}):
            self.assertEqual(set(r.result(v,True)['B']),set(result['B']))

    def test_promotion_requires_union_idf(self):
        src,s=fixture(120)
        r=Ranking(src,'foo',s)
        changed=r.h.copy()
        changed[61]=3.
        with self.assertRaises(ValueError):
            r.result(changed,True)
        actual=r.result(changed)
        newb=[dict(file_path=r.paths[i],rank=j+1,score=float(changed[i])) for j,i in enumerate(np.argsort(-changed))]
        union={v['file_path'] for route in (src['a'],newb) for v in route[:50]}
        e=anchors('foo',{p:s[r.index[p]] for p in union})[0]
        ab=rank_variants(src['a'],newb,e,[.5],[.5])['score_a0.5_e0.5']
        self.assertEqual(actual['AB'],ab)
        self.assertIn(r.paths[61],actual['B'])
        self.assertEqual(len(r.anchor),2)

    def test_zero_range_and_short_files(self):
        src,_=fixture(2)
        for arm in ('a','b'):
            for row in src[arm]:
                row['score']=1.
            self.assertFalse(any(normalize(src[arm]).values()))
        self.assertEqual(len(Ranking(src).result()['AB']),2)
        self.assertFalse(unit(np.array([2.,2.])).any())

    def test_missing_candidates_rejected(self):
        src,_=fixture()
        src['a'].pop()
        with self.assertRaises(ValueError):
            Ranking(src)

    def test_cross_chunk_and_same_chunk(self):
        idx=np.array([[0,1,5],[0,6,7],[1,1,2]])
        vec=np.array([[1.,1.,1.,0.,0.],[0.,0.,0.,1.,1.],[0.,0.,0.,0.,0.]])
        file,chunk=views(2,idx,vec)
        v=semantic(file,chunk,idx)
        self.assertEqual((v['B7'][0],v['B8'][0]),(0.,1.))
        self.assertTrue(all(np.isfinite(x).all() for x in v.values()))

    def test_spurious_file_max(self):
        r=Ranking(fixture(2)[0])
        idx=np.array([[0,1,2],[0,3,5],[1,1,2],[1,3,5]])
        fs=np.ones((5,2))
        c=np.ones((5,4))
        c[2,0]=.2
        c[3,2]=.3
        g={'calls':[[r.paths[0],'start',r.paths[1],'end',1]],'imports':[],
           'symbols':{r.paths[1]:[['end',1,2,'sig','']]}}
        self.assertAlmostEqual(match(r,g,idx,c,fs,True)[1][1],.2)
        self.assertAlmostEqual(match(r,g,idx,c,fs,False)[1][1],1.)
        self.assertFalse(match(r,g,idx,c,fs,True)[1][0])

    def test_directed_null(self):
        edges={(0,1),(0,2),(2,3),(3,4),(4,0),(4,2)}
        rewired=rewire(edges,106)
        self.assertEqual(len(edges),len(rewired))
        self.assertTrue(all(a!=b for a,b in rewired))
        for i in (0,1):
            self.assertEqual(Counter(p[i] for p in edges),Counter(p[i] for p in rewired))
        self.assertEqual(rewired,rewire(edges,106))

    def test_no_neighbours(self):
        self.assertTrue(all(not x.any() for x in propagate(np.array([1.,0.]),set())))
        vote,_,_=propagate(np.array([1.,.4,0.]),{(0,1),(2,0)},1)
        np.testing.assert_array_equal(vote,[0.,1.,0.])


if __name__=='__main__':
    unittest.main()
