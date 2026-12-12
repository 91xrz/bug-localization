"""Package the development-selected4B candidate without copying pretrained weights."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_head_distillation import read,save
from bug_localization.snapshot import sha256_file


def run(out):
    selection=read(out/'selection_locked.json');choice=selection['selected']
    report=read(out/'independent_audit.json')
    if report['status']!='passed':raise ValueError('Require completed audit before packaging')
    target=out/'selected_student';target.mkdir(exist_ok=False)
    adapter=None
    if choice['adapter']:
        source=Path(choice['adapter'])
        shutil.copytree(source,target/'adapter');shutil.copy2(source.parent/'protocol.json',target/'protocol.json')
        config=read(target/'adapter/adapter_config.json')
        if sha256_file(target/'adapter/adapter.safetensors')!=config['adapter_sha256']:
            raise ValueError('Adapter copy changed')
        if sha256_file(target/'protocol.json')!=config['protocol_sha256']:
            raise ValueError('Adapter protocol copy changed')
        adapter=str((target/'adapter').resolve())
    config={'model_path':str((ROOT/choice['model_path']).resolve()),'adapter_path':adapter,
        'model_size':'4B','input_tokens':choice['input_tokens'],'microbatch_tokens':choice['microbatch_tokens'],
        'student_weight':choice['weight'],'requires_existing_ABC_head_and_scores':True,'head':10,'tail':'unchanged',
        'method_selected_on_development':selection['recommended_method'],'arm':choice['arm'],'epoch':choice['epoch'],
        'instruction':read(ROOT/'configs/retrieval/reranker.json')['instruction'],
        'encoding':'bug_localization.head_distillation.encode_input',
        'ranking':'minmax each student/baseline score vector, combine with frozen weight, tie by baseline order',
        'loader':'bug_localization.sharded_reranking.ShardedLocalReranker; optional train_c_lora.load_adapter',
        'selection_sha256':sha256_file(out/'selection_locked.json')}
    save(target/'inference_config.json',config)
    save(target/'verification.json',{'status':'passed','config_sha256':sha256_file(target/'inference_config.json'),
         'program_sha256':sha256_file(Path(__file__))})
    print('Packaged4B candidate',target,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/head_distillation/20261129_4b_v1')
    run(p.parse_args().output.resolve())
