"""Examples inside issue text must not be run, or interpreted as a failing execution."""
import unittest

from bug_localization.rghr2_binding import extract
from bug_localization.rghr2_report import calls, literal_agreement, match


class ReportCallTests(unittest.TestCase):
    def test_nested_strings_and_multiline(self):
        items = calls(">>> pkg.parse(\n 'a)b', mode='strict'\n)\nobj.name(inner(2))")
        self.assertEqual(items['parse'][0]['args'], ["'a)b'"])
        self.assertEqual(items['parse'][0]['keywords'], [['mode', "'strict'"]])
        self.assertEqual(items['inner'][0]['args'], ['2'])

    def test_dynamic_unfinished_and_non_call(self):
        self.assertFalse(calls('def parse(x): pass\nrun(...)\nrun(**args)\nother(*x)\nf(4,'))
        self.assertEqual(len(calls('f(x) and f(x)')['f']), 1)

    def test_conservative_constant_comparison(self):
        self.assertFalse(literal_agreement('foo()', 'foo()'))
        self.assertFalse(literal_agreement('True', '1'))
        self.assertTrue(literal_agreement('0x10', '16'))
        self.assertTrue(literal_agreement('None', 'None'))

    def test_report_and_repository_values_may_disagree(self):
        fn = extract(b'def read(x):\n if x is None: raise ValueError(x)')['defs']['read']
        site = dict(i=2,j=7,chain='pkg.read',callee='read',params={'x':['pos', 'None', [2]]})
        rows,n,_ = match('read(3)',[site],lambda *_:fn)
        self.assertEqual((n,rows[0]['common'],rows[0]['equal']),(1,['x'],[]))
        self.assertEqual(rows[0]['events'][0]['issue'], 'conflict')
        self.assertEqual(rows[0]['events'][0]['static'], 'consistent')
        rows,_,_ = match('pkg.read(x=None)',[site],lambda *_:fn)
        self.assertEqual(rows[0]['equal'], ['x'])
        self.assertEqual(rows[0]['events'][0]['issue'], 'consistent')
        rows,_,ambiguous = match('read(3)',[site,dict(site, j=6)],lambda *_:fn)
        self.assertEqual((rows,ambiguous),([],1))

    def test_restricted_to_original_head(self):
        site = dict(i=10,j=17,chain='read',callee='read')
        self.assertEqual(match('read(3)', [site],lambda *_:self.fail()), ([],1,0))
