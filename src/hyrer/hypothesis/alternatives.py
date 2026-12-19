"""Native model adapters retained for the formal B-generator sensitivity controls."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from hyrer.hypothesis.generation import PROMPT_DIRECT, FIELDS, parse_hypothesis
from hyrer.retrieval.embeddings import digest
from hyrer.model_files import required_model_files
from hyrer.data.snapshot import sha256_file
FROZEN_PROMPT_SOURCE = Path(__file__).with_name('generation.py')
PROTOCOL = 'hyrer_native_generator_v1'
SETTINGS = {'max_input_tokens':16384, 'max_new_tokens':1024, 'dtype':'bfloat16',
            'attention_implementation':'sdpa','do_sample':False,'num_beams':1,
            'repetition_penalty':1.0,'seed':42,'enable_thinking':False}
ACCELERATE_VERSION = '1.12.0'
ARMS = {'gemma4_12b':'gemma4_unified','qwen25_7b':'qwen2'}
def report_sha(report):
    return hashlib.sha256(report.encode('utf-8')).hexdigest()


def generation_settings(config):
    actual = {key: config.get(key) for key in SETTINGS}
    if actual != SETTINGS:
        raise ValueError('B generator replacement requires the frozen prompt/output/runtime budgets')
    return actual


class NativeGenerator:
    """Load only tokenizer/config during preflight; load BF16 weights on demand."""
    def __init__(self, project, config, arm, selection):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        self.settings = generation_settings(config)
        self.path = project / config['arms'][arm]['model_path']
        names = required_model_files(self.path)
        names = sorted(set(names) | {p.name for p in self.path.iterdir()
            if p.is_file() and (p.suffix in {'.json', '.jinja', '.model'} or p.name == 'tokenizer.model.v3')})
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        self.model_config = AutoConfig.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        if self.model_config.model_type not in {'mistral', 'qwen2'}:
            raise ValueError('Only the frozen local Mistral/Qwen2 text-model arms are supported')
        self.native_generation = GenerationConfig.from_pretrained(self.path, local_files_only=True)
        eos = self.native_generation.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]
        if not self.eos_ids or any(type(v) is not int for v in self.eos_ids):
            raise ValueError('Native generation config lacks valid EOS tokens')
        self.pad_id = self.native_generation.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        if self.settings['max_input_tokens'] + self.settings['max_new_tokens'] > self.model_config.max_position_embeddings:
            raise ValueError('Frozen generation budgets exceed native model context')
        self.model = None
        self.identity = {
            'protocol': PROTOCOL, 'arm': arm, 'arm_config': config['arms'][arm],
            'model_path': config['arms'][arm]['model_path'], 'model_type': self.model_config.model_type,
            'model_files_sha256': {name: sha256_file(self.path / name) for name in names},
            'prompt': PROMPT_DIRECT, 'prompt_sha256': report_sha(PROMPT_DIRECT),
            'prompt_source_sha256': sha256_file(FROZEN_PROMPT_SOURCE),
            'chat_template': self.tokenizer.chat_template,
            'chat_template_sha256': digest(self.tokenizer.chat_template),
            'tokenizer_class': type(self.tokenizer).__name__, 'generation_settings': self.settings,
            'eos_token_ids': self.eos_ids, 'pad_token_id': self.pad_id,
            'native_generation_config': self.native_generation.to_dict(),
            'selection_sha256': selection['selection_sha256'],
            'dependencies': {name: version(name) for name in ('torch', 'transformers', 'tokenizers', 'safetensors')},
            'implementation_sha256': {str(path.relative_to(project)): sha256_file(path) for path in (
                Path(__file__), project / 'experiments/sensitivity/generate.py',
                project / 'src/hyrer/hypothesis/generation.py',
                project / 'src/hyrer/model_files.py')},
        }

    def tokenize(self, payload):
        return self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': PROMPT_DIRECT},
             {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
            tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=True,
            enable_thinking=False)

    def complete(self, inputs):
        import torch
        from transformers import AutoModelForCausalLM, GenerationConfig, set_seed
        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError('The B generator requires its assigned CUDA GPU')
            self.model = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True,
                trust_remote_code=False, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
        set_seed(42)
        # Use an explicit neutral generation config: Qwen's repository default
        # repetition penalty (1.1) must not silently differ from the other arm.
        settings = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=1024, use_cache=True, eos_token_id=self.eos_ids,
            pad_token_id=self.pad_id, bos_token_id=self.model_config.bos_token_id)
        tensor_inputs = {key: value.to('cuda:0') for key, value in inputs.items()}
        input_length = tensor_inputs['input_ids'].shape[1]
        with torch.inference_mode():
            output = self.model.generate(**tensor_inputs, generation_config=settings, logits_to_keep=1)
        token_ids = output[0, input_length:].detach().cpu().tolist()
        if not token_ids:
            raise RuntimeError('Model returned no generated tokens')
        if token_ids[-1] not in self.eos_ids and len(token_ids) < self.settings['max_new_tokens']:
            raise RuntimeError('Model stopped before EOS without exhausting the output budget')
        return {'raw': self.tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                'output_token_ids': token_ids, 'output_tokens': len(token_ids),
                'finished': token_ids[-1] in self.eos_ids,
                'cuda_device': torch.cuda.get_device_name(0)}

def model_loading(config, arm, model_config):
    """Explicit logical-device map, with no quantization or CPU/disk fallback."""
    settings = config['arms'][arm]
    devices = settings['generation_devices']
    if arm == 'gemma4_12b':
        if (devices != [0, 1] or settings['generation_device_map'] != 'fixed_24_layers_per_gpu'
                or model_config.text_config.num_hidden_layers != 48
                or not model_config.text_config.tie_word_embeddings):
            raise ValueError('Gemma requires the frozen two-GPU, tied-embedding 48-layer map')
        placement = {
            'model.language_model.embed_tokens': 0,
            'model.language_model.rotary_emb': 0,
            'model.language_model.norm': 1,
            'model.embed_vision': 0,
            'model.embed_audio': 0,
            'lm_head': 0,
        }
        placement.update({f'model.language_model.layers.{layer}': int(layer >= 24) for layer in range(48)})
        model_class = 'Gemma4UnifiedForConditionalGeneration'
    else:
        if devices != [1]:
            raise ValueError('The additional Qwen arm requires physical GPU1 only')
        placement, model_class = {'': 0}, 'Qwen2ForCausalLM'
    return {
        'model_class': model_class, 'dtype': 'bfloat16', 'attention_implementation': 'sdpa',
        'generation_devices': devices, 'device_map': placement,
        'quantization': None, 'cpu_offload': False, 'disk_offload': False,
        'tie_word_embeddings': model_config.get_text_config().tie_word_embeddings,
        'input_device': 'input-embedding device', 'logits_to_keep': 1,
        'checkpoint_policy': 'Load the complete native checkpoint; retain all original weights and native input/output embedding tying',
        'generation_policy': 'Frozen greedy neutral GenerationConfig; native EOS/pad/BOS only; no sampling or thinking',
    }


def validate_loaded_model(model, loading, expected):
    """Reject incomplete checkpoints, changed precision and hidden offloading."""
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    missing = set(loading.get('missing_keys', []))
    if tied:
        missing.discard('lm_head.weight')
    if missing or any(loading.get(k) for k in ('unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Additional generator checkpoint did not load cleanly: ' + str(loading))
    if tied != expected['tie_word_embeddings']:
        raise ValueError('Native input/output embedding tying changed')
    actual_map = getattr(model, 'hf_device_map', None)
    if actual_map is None:
        # Transformers may omit dispatch metadata when the entire model is on one GPU.
        # Only that whole-model placement can be established from parameter devices alone.
        if len(expected['generation_devices']) != 1 or expected['device_map'] != {'': 0}:
            raise ValueError('Explicit device map is required for the frozen multi-GPU placement')
    elif {name: str(device) for name, device in actual_map.items()} != {
            name: str(device) for name, device in expected['device_map'].items()}:
        raise ValueError('Actual device map differs from the frozen explicit placement')
    allowed = set(range(len(expected['generation_devices'])))
    parameter_devices = set()
    for name, parameter in model.named_parameters():
        if parameter.device.type != 'cuda' or parameter.device.index not in allowed:
            raise ValueError('Unexpected CPU/disk/meta model parameter: ' + name)
        if parameter.is_floating_point() and str(parameter.dtype) != 'torch.bfloat16':
            raise ValueError('Additional generator parameter precision changed: ' + name)
        parameter_devices.add(parameter.device.index)
    if not parameter_devices:
        raise ValueError('Cannot verify placement without model parameters')
    if actual_map is None:
        actual_map = {'': next(iter(parameter_devices))}
    return dict(actual_map)


def json_metadata(value):
    if isinstance(value, dict):
        return {key: json_metadata(item) for key, item in value.items()}
    if isinstance(value, set):
        return [json_metadata(item) for item in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [json_metadata(item) for item in value]
    return value


class AdditionalNativeGenerator(NativeGenerator):
    """Reuse the frozen native tokenization and record/error contract unchanged."""
    def __init__(self, project, config, arm, selection):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        if arm not in ARMS:
            raise ValueError('Unknown additional B-generator arm')
        if version('accelerate') != ACCELERATE_VERSION:
            raise ValueError('Install accelerate==1.12.0 for the retained native-model controls')
        self.settings = generation_settings(config)
        self.path = project / config['arms'][arm]['model_path']
        names = sorted(set(required_model_files(self.path)) | {p.name for p in self.path.iterdir()
            if p.is_file() and (p.suffix in {'.json', '.jinja', '.model'} or p.name == 'tokenizer.model.v3')})
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        self.model_config = AutoConfig.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        if self.model_config.model_type != ARMS[arm]:
            raise ValueError('Additional model architecture differs from its assigned arm')
        self.loading = model_loading(config, arm, self.model_config)
        self.native_generation = GenerationConfig.from_pretrained(self.path, local_files_only=True)
        eos = self.native_generation.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]
        if not self.eos_ids or any(type(value) is not int for value in self.eos_ids):
            raise ValueError('Native generation configuration lacks valid EOS IDs')
        self.pad_id = self.native_generation.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.text_config = self.model_config.get_text_config()
        if self.settings['max_input_tokens'] + self.settings['max_new_tokens'] > self.text_config.max_position_embeddings:
            raise ValueError('Frozen token budgets exceed native text context')
        self.model = None
        self.identity = {
            'protocol': PROTOCOL, 'arm': arm, 'arm_config': config['arms'][arm],
            'model_path': config['arms'][arm]['model_path'], 'model_type': self.model_config.model_type,
            'model_files_sha256': {name: sha256_file(self.path / name) for name in names},
            'prompt': PROMPT_DIRECT, 'prompt_sha256': report_sha(PROMPT_DIRECT),
            'prompt_source_sha256': sha256_file(FROZEN_PROMPT_SOURCE),
            'chat_template': self.tokenizer.chat_template, 'chat_template_sha256': digest(self.tokenizer.chat_template),
            'tokenizer_class': type(self.tokenizer).__name__, 'generation_settings': self.settings,
            'eos_token_ids': self.eos_ids, 'pad_token_id': self.pad_id,
            'native_generation_config': self.native_generation.to_dict(),
            'selection_sha256': selection['selection_sha256'], 'model_loading': self.loading,
            'dependencies': {name: version(name) for name in ('torch', 'transformers', 'tokenizers', 'safetensors', 'accelerate')},
            'implementation_sha256': {str(path.relative_to(project)): sha256_file(path) for path in (
                Path(__file__), project / 'experiments/sensitivity/generate.py',
                project / 'src/hyrer/hypothesis/alternatives.py',
                project / 'src/hyrer/hypothesis/generation.py',
                project / 'src/hyrer/model_files.py')},
        }

    def complete(self, inputs):
        import torch
        from transformers import AutoModelForCausalLM, GenerationConfig, set_seed
        if self.model is None:
            visible = ','.join(map(str, self.loading['generation_devices']))
            if os.environ.get('CUDA_VISIBLE_DEVICES') != visible or torch.cuda.device_count() != len(self.loading['generation_devices']):
                raise RuntimeError('Expose exactly the frozen generation GPUs: ' + visible)
            for device in range(len(self.loading['generation_devices'])):
                with torch.cuda.device(device):
                    if not torch.cuda.is_bf16_supported():
                        raise RuntimeError('Each assigned GPU must support native BF16')
            self.model, loading_info = AutoModelForCausalLM.from_pretrained(
                self.path, local_files_only=True, trust_remote_code=False,
                dtype=torch.bfloat16, attn_implementation='sdpa',
                device_map=self.loading['device_map'], output_loading_info=True)
            actual_device_map = validate_loaded_model(self.model, loading_info, self.loading)
            self.model.eval()
            self.actual_loading = {'model_class': type(self.model).__name__,
                'device_map': actual_device_map, 'loading_info': json_metadata(loading_info),
                'dtype': str(self.model.dtype),
                'gpu_names': [torch.cuda.get_device_name(i) for i in range(len(self.loading['generation_devices']))]}
            if type(self.model).__name__ != self.loading['model_class']:
                raise ValueError('AutoModel selected a different native generator class')
        set_seed(42)
        settings = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=1024, use_cache=True, eos_token_id=self.eos_ids,
            pad_token_id=self.pad_id, bos_token_id=self.text_config.bos_token_id)
        input_device = self.model.get_input_embeddings().weight.device
        tensor_inputs = {key: value.to(input_device) for key, value in inputs.items()}
        input_length = tensor_inputs['input_ids'].shape[1]
        with torch.inference_mode():
            output = self.model.generate(**tensor_inputs, generation_config=settings, logits_to_keep=1)
        token_ids = output[0, input_length:].detach().cpu().tolist()
        if not token_ids:
            raise RuntimeError('Model returned no generated tokens')
        if token_ids[-1] not in self.eos_ids and len(token_ids) < self.settings['max_new_tokens']:
            raise RuntimeError('Model stopped before EOS without exhausting the output budget')
        return {'raw': self.tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                'output_token_ids': token_ids, 'output_tokens': len(token_ids),
                'finished': token_ids[-1] in self.eos_ids,
                'cuda_device': torch.cuda.get_device_name(input_device), 'model_loading': self.actual_loading}
