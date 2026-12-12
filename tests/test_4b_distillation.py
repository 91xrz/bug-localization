from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
import run_4b_distillation as training
from bug_localization.head_distillation import objective
from bug_localization.sharded_reranking import json_metadata


class FourBDistillationTests(unittest.TestCase):
    def test_replayed_report_gradient_matches_loss(self):
        scores=torch.nn.Parameter(torch.tensor([.3,1.7,-.8,1.1]))
        group={'row':{'head':['a','b','c','d'],'gold':['a','d'],'teacher_ranks':[1,0,3,2]},
               'ids':[[i]*n for i,n in enumerate([2,5,3,4])]}
        cfg={'microbatch_tokens':6,'teacher_weight':.5,'protection_weight':.25}
        reference=objective(scores,[True,False,False,True],[1,0,3,2],'distill_guarded')/4
        wanted,=torch.autograd.grad(reference,scores)
        def logits(rr,ids):return scores[[ids_[0] for ids_ in ids]]
        rr=SimpleNamespace(model=SimpleNamespace(device=torch.device('cpu')))
        with patch.object(training,'logits',logits),patch('run_head_distillation.logits',logits):
            value=training.replay_update(rr,group,cfg,'distill_guarded',4)
        self.assertAlmostEqual(value,float(reference.detach())*4)
        self.assertTrue(torch.allclose(scores.grad,wanted,atol=1e-7,rtol=0))

    def test_loading_metadata_is_json_compatible(self):
        import json
        value=json_metadata({'missing':set(),'nested':({'keys':{'b','a'}},)})
        self.assertEqual(json.loads(json.dumps(value)),{'missing':[],'nested':[{'keys':['a','b']}]})


if __name__=='__main__':unittest.main()
