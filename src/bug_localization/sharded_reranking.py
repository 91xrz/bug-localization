"""Local reranker loading with audited safetensors shard support."""
from importlib.metadata import version
import json
from pathlib import Path

from .reranking import LocalReranker, PREFIX, SUFFIX, validate_config
from .snapshot import sha256_file


def json_metadata(value):
    if isinstance(value, dict):
        return {k: json_metadata(v) for k, v in value.items()}
    if isinstance(value, set):
        return [json_metadata(v) for v in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [json_metadata(v) for v in value]
    return value


def weight_files(path):
    index = path / 'model.safetensors.index.json'
    if index.exists():
        mapping = json.loads(index.read_text())['weight_map']
        names = sorted(set(mapping.values()))
        if not names or any(Path(name).name != name or not (path/name).is_file() for name in names):
            raise ValueError('Incomplete or invalid checkpoint shards')
        return ['model.safetensors.index.json', *names]
    if (path/'model.safetensors').is_file():
        return ['model.safetensors']
    raise ValueError('No local safetensors checkpoint')


class ShardedLocalReranker(LocalReranker):
    def __init__(self, project, config):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        validate_config(config)
        self.config = dict(config)
        path = (Path(project)/config['model_path']).resolve()
        names = weight_files(path)
        names += ['config.json','tokenizer.json','tokenizer_config.json']
        for optional in ('special_tokens_map.json','chat_template.jinja'):
            if (path/optional).exists():
                names.append(optional)
        hashes = {name:sha256_file(path/name) for name in names}
        device = torch.device(config['device'])
        dtype = torch.bfloat16 if device.type=='cuda' else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False,padding_side='left')
        self.prefix = self.tokenizer.encode(PREFIX,add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX,add_special_tokens=False)
        self.no_id,self.yes_id = [self.tokenizer.encode(word,add_special_tokens=False) for word in ('no','yes')]
        if len(self.no_id)!=1 or len(self.yes_id)!=1 or self.no_id==self.yes_id:
            raise ValueError('Expected distinct single-token yes/no labels')
        self.model, loading = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
            trust_remote_code=False,dtype=dtype,attn_implementation='sdpa',output_loading_info=True)
        missing = set(loading.get('missing_keys',[]))
        tied = self.model.config.tie_word_embeddings and self.model.get_input_embeddings().weight.data_ptr()==self.model.get_output_embeddings().weight.data_ptr()
        if tied:
            missing.discard('lm_head.weight')
        if missing or loading.get('unexpected_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError('Checkpoint did not load cleanly: '+str(loading))
        self.model = self.model.to(device).eval()
        self.model.config.use_cache = False
        if config['max_tokens'] > self.model.config.max_position_embeddings:
            raise ValueError('Student input exceeds model context')
        self.identity = {'path':str(path),'files_sha256':hashes,'torch':version('torch'),'transformers':version('transformers'),
            'dtype':str(dtype),'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'parameter_count':sum(p.numel() for p in self.model.parameters()),
            'loading_info':json_metadata(loading),'tied_output_head':bool(tied),'score':'logit(yes) - logit(no)',
            'prompt_prefix':PREFIX,'prompt_suffix':SUFFIX}
