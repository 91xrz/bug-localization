from types import SimpleNamespace
import unittest

from hyrer.evaluation.sensitivity import normalized_ranking, gate_rankings
from hyrer.hypothesis.alternatives import generation_settings, SETTINGS, model_loading
from hyrer.reranking.inference import fuse_scores


class SensitivityTests(unittest.TestCase):
    def records(self, count=12):
        paths=[f'f{i}.py' for i in range(count)]
        inp=dict(status='ok',query='report',paths=paths,prior=dict.fromkeys(paths,.5),
                 documents=[dict(chunk_id=p,file_path=p,embedding_text=p) for p in paths])
        z=dict.fromkeys(paths,1.)
        fusion=dict(head=10,joint_weight=.25,prior_weight=4.)
        u=dict.fromkeys(paths[:10],1.)
        rec=dict(status='ok',chunks=[1.]*count,order=paths,z=z,u=u,fusion=fusion,
                 ranking=fuse_scores(paths,z,u,inp['prior']))
        return inp,rec

    def test_normalization_preserves_exact_ties_and_tail(self):
        inp,rec=self.records()
        for method in ('clip12','minmax'):
            self.assertEqual(normalized_ranking(inp,rec,method),inp['paths'])
        with self.assertRaises(ValueError):normalized_ranking(inp,rec,'unused')

    def test_gate_requires_full_joint_and_uses_ab_order_for_no_max(self):
        inp,rec=self.records()
        with self.assertRaises(ValueError):gate_rankings(inp,rec,rec)
        full=dict(rec,u=dict.fromkeys(inp['paths'],1.),fusion=dict(head=50,joint_weight=.25,prior_weight=4.))
        inp['paths']=list(reversed(inp['paths']))
        # Equal Max scores must follow each prepared input's AB order.
        rec['order']=inp['paths'];rec['u']=dict.fromkeys(inp['paths'][:10],1.);rec['ranking']=inp['paths']
        full['order']=inp['paths'];full['ranking']=inp['paths']
        ranks=gate_rankings(inp,rec,full)
        self.assertEqual(ranks['u50'],inp['paths'])
        self.assertEqual(ranks['fixed_u50'],inp['paths'])

    def test_generator_settings_reject_changed_budget(self):
        self.assertEqual(generation_settings(dict(SETTINGS)),SETTINGS)
        with self.assertRaises(ValueError):generation_settings(dict(SETTINGS,max_new_tokens=2048))

    def test_gemma_native_layout_keeps_tied_embeddings_and_fixed_partition(self):
        model=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=48,tie_word_embeddings=True),
                              get_text_config=lambda:SimpleNamespace(tie_word_embeddings=True))
        config={'arms':{'gemma4_12b':{'generation_devices':[0,1],
                                    'generation_device_map':'fixed_24_layers_per_gpu'}}}
        result=model_loading(config,'gemma4_12b',model)
        self.assertEqual(result['device_map']['model.language_model.layers.23'],0)
        self.assertEqual(result['device_map']['model.language_model.layers.24'],1)
        self.assertEqual(result['device_map']['lm_head'],result['device_map']['model.language_model.embed_tokens'])
