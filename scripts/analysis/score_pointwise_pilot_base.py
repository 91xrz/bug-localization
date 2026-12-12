"""Measure initial training-sample fidelity without updating any model weights."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_4b_distillation import load_model, verify
from run_head_distillation import read, save, now, encoded, evaluate
from train_c_lora import install
from bug_localization.snapshot import sha256_file

out = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'
cfg = verify(out)['config']
torch.set_num_threads(6)
torch.manual_seed(cfg['seed'])
rr = load_model(out, 'cuda:1')
install(rr.model, cfg['rank'], cfg['alpha'])
eval_cfg = {**cfg, 'microbatch_tokens': cfg['inference_microbatch_tokens']}
validation = read(out / 'data/validation.json')
probe = evaluate(rr, encoded(rr, validation[:1], cfg['input_tokens']), eval_cfg)['records'][0]
reference = read(out / 'trials/gold_control/base_probe.json')
if probe['id'] != reference['id'] or probe['scores'] != reference['scores']:
    raise ValueError('Initial model probe differs from the matched controls')
result = evaluate(rr, encoded(rr, read(out / 'data/train.json'), cfg['input_tokens']), eval_cfg)
target = out / 'base_train.json'
if target.exists():
    raise FileExistsError(target)
save(target, result)
save(out / 'base_train_audit.json', {'created_at': now(), 'source_protocol_sha256': sha256_file(out / 'protocol.json'),
    'predictions_sha256': sha256_file(target), 'script_sha256': sha256_file(Path(__file__)),
    'initial_probe_matches_control': True, 'optimizer_steps': 0, 'training_reports': 50,
    'purpose': 'Measure teacher agreement before versus after training; does not select samples or checkpoints.'})
print(result['summary'], flush=True)
