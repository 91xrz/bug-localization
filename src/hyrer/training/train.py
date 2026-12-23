"""Fixed-setting single-adapter training for E1/E3/E5/E6 loss comparisons."""
import hashlib
import json
from pathlib import Path
import random

from hyrer.config import ROOT, write_json
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.pipeline import is_single_a, validate_c
from hyrer.reranking.fusion import file_max, select_pairs


def default_training_config(rows):
    single = rows and is_single_a(rows[0]['input'])
    return ROOT / 'configs' / ('training-single-a.yaml' if single else 'training.yaml')


def validate_records(rows):
    """Reject missing reports, altered labels, and development/test contamination."""
    expected = SWEProtocol()._rows('train')
    if len(rows) != len(expected):
        raise ValueError('Training input must contain all 600 fixed training reports')
    by_row = {r['dataset_row']:r for r in rows}
    if len(by_row) != len(rows):
        raise ValueError('Duplicate training dataset row')
    if len({is_single_a(row['input']) for row in rows}) > 1:
        raise ValueError('Cannot mix single A and legacy training inputs')
    for ref in expected:
        row = by_row.get(ref['dataset_row'])
        if row is None or any(row.get(k) != ref[k] for k in ('position','repository','issue_id','before_fix_sha','query_sha256')):
            raise ValueError('Training report identity differs from the fixed split')
        if hashlib.sha256(json.dumps(row['gold'],sort_keys=True).encode()).hexdigest() != ref['labels_sha256']:
            raise ValueError('Training labels differ from the fixed split')
        validate_c(row['input'])
    return [by_row[r['dataset_row']] for r in expected]


def prepare_supervision(rows, model_config, train_config):
    """Sample using labels/base Max only, then record base/4B teacher scores."""
    from hyrer.reranking.evidence import rerank_document_text
    from hyrer.reranking.model import LocalReranker
    from hyrer.reranking.inference import score_texts
    rows = validate_records(rows)
    result = [dict(row) for row in rows]
    for role,path in [('base_scores',model_config['model_path']),('teacher_scores',train_config['teacher'])]:
        rr = LocalReranker(ROOT,dict(model_config,model_path=path,batch_size=8 if role=='teacher_scores' else 16))
        for row in result:
            inp = row['input']
            if inp['status'] == 'failed' or not inp['paths']:
                row[role] = {}
                continue
            paths, documents = inp['paths'], inp['documents']
            if role == 'teacher_scores':
                key = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
                order = sorted(paths,key=lambda p:-row['base_scores'][p])
                pairs = select_pairs(key,order,row['gold'],train_config['pair_seed'])
                if not pairs:
                    row[role] = {}
                    continue
                needed = {p[k] for p in pairs for k in ('left','right')}
                paths = [p for p in paths if p in needed]
                documents = [d for d in documents if d['file_path'] in needed]
            chunks = score_texts(rr,inp['query'],[rerank_document_text(d) for d in documents])
            _,row[role] = file_max(paths,documents,chunks)
        del rr
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def train(rows, model_config, config, output, *, journal=None):
    import torch
    from safetensors.torch import save_file
    from hyrer.data.snapshot import sha256_file
    from hyrer.reranking.model import LocalReranker
    from .adapter import install, adapter_params
    from .examples import encode_report, update_report
    from .objective import mixed_update, training_scale
    rows = validate_records(rows)
    objective = config['objective']
    if objective not in ('label','kd','mixed','filtered'):
        raise ValueError('Unknown training objective')
    if (type(config['epochs']) is not int or config['epochs']<1
            or config['learning_rate']<=0 or config['accumulate_reports']<1):
        raise ValueError('Invalid training configuration')
    torch.manual_seed(config['seed'])
    rr = LocalReranker(ROOT,model_config)
    groups, margins = {}, []
    for row in rows:
        inp = row['input']
        if inp['status'] == 'failed' or not inp['paths']:
            continue
        base = row['base_scores']
        order = sorted(inp['paths'],key=lambda p:-base[p])
        key = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
        pairs = select_pairs(key,order,row['gold'],config['pair_seed'])
        if 'pairs' in row and pairs != row['pairs']:
            raise ValueError('Sampled pairs changed after supervision was frozen')
        if not pairs:
            continue
        needed = {p[k] for p in pairs for k in ('left','right')}
        teacher = None if objective=='label' else {p:row['teacher_scores'][p] for p in needed}
        groups[key] = encode_report(rr,inp,pairs,row['gold'],model_config['max_tokens'],teacher)
        if teacher is not None:
            margins.extend((base[p['left']]-base[p['right']],teacher[p['left']]-teacher[p['right']]) for p in pairs)
    if not groups:
        raise ValueError('No eligible training reports produced positive-negative pairs')
    expected_reports = config.get('expected_reports')
    if expected_reports is not None and len(groups) != expected_reports:
        raise ValueError(f'Expected {expected_reports} eligible reports, got {len(groups)}')
    total_pairs = sum(len(g['pairs']) for g in groups.values())
    expected_pairs = config.get('expected_pairs')
    if expected_pairs is not None and total_pairs != expected_pairs:
        raise ValueError(f'Expected {expected_pairs} training pairs, got {total_pairs}')
    computed_scale = training_scale(margins) if margins else None
    configured_scale = config.get('scale')
    if configured_scale is not None:
        if computed_scale is not None and abs(computed_scale - configured_scale) > 1e-8:
            raise ValueError('Training scale differs from frozen base/teacher supervision')
        effective_scale = configured_scale
    else:
        effective_scale = computed_scale
    if objective in ('mixed','filtered') and effective_scale is None:
        raise ValueError('Mixed or filtered objective requires a valid training scale')
    protocol = dict(config, scale=effective_scale, eligible_reports=len(groups), pair_count=total_pairs)
    # Preserve and verify the training-only RMS, but remove its effect on the
    # signed margin MSE for the matched, fixed-eta control.
    if config.get('unscaled_kd'):
        if objective != 'mixed' or computed_scale is None or configured_scale is not None:
            raise ValueError('The unscaled control needs a mixed objective and a measured training RMS')
        effective_scale = 1.0
        protocol.update(calibration_rms=computed_scale, scale=effective_scale)
    if is_single_a(rows[0]['input']):
        protocol.update(mode='single_route', retrieval_backend=rows[0]['input']['retrieval_backend'])
    output = Path(output)
    if journal is None:
        output.mkdir(parents=True,exist_ok=False)
        write_json(output/'protocol.json',protocol)
    else:
        journal.bind(protocol, rr.identity)
    torch.manual_seed(config['seed'])
    targets = install(rr.model,config['rank'],config['alpha'])
    params = adapter_params(rr.model)
    if config['gradient_checkpointing']:
        rr.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        rr.model.enable_input_require_grads()
    rr.model.config.use_cache = False
    rr.model.train()
    if any(m.p != 0 for m in rr.model.modules() if isinstance(m,torch.nn.Dropout)):
        raise ValueError('Nonzero dropout invalidates score-gradient replay')
    optimizer = torch.optim.AdamW(params.values(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    first, previous = journal.restore(params,optimizer) if journal else (1, [])
    for epoch in range(first,config['epochs']+1):
        order = list(groups)
        random.Random(config['seed']+1000003*epoch).shuffle(order)
        losses = previous if epoch==first else []
        for start in range(len(losses),len(order),config['accumulate_reports']):
            keys = order[start:start+config['accumulate_reports']]
            optimizer.zero_grad(set_to_none=True)
            for key in keys:
                args = (rr,groups[key],config['microbatch_tokens'],len(keys))
                value = (mixed_update(*args,effective_scale,config['eta'],objective=='filtered')[0]
                         if objective in ('mixed','filtered') else update_report(*args))
                losses.append(value)
            torch.nn.utils.clip_grad_norm_(params.values(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            if journal is not None:
                journal.step(epoch,order,losses,params,optimizer)
        folder=output/f'epoch{epoch}'
        folder.mkdir(exist_ok=journal is not None)
        save_file({k:p.detach().cpu().contiguous() for k,p in params.items()},str(folder/'adapter.safetensors'))
        write_json(folder/'adapter_config.json',dict(format='c_lora_qv_v1',rank=config['rank'],alpha=config['alpha'],
            targets=targets,base_files_sha256=rr.identity['files_sha256'],instruction=rr.config['instruction'],
            adapter_sha256=sha256_file(folder/'adapter.safetensors'),protocol_sha256=sha256_file(output/'protocol.json')))
        write_json(folder/'training.json',dict(epoch=epoch,seed=config['seed'],objective=objective,reports=len(groups),
                                             pairs=total_pairs,scale=effective_scale,
                                             mean_loss=sum(losses)/len(losses)))
        if journal is not None:
            journal.epoch(epoch,order,losses,params,optimizer)
        print(f'Epoch {epoch}: {len(groups)} reports ({total_pairs} pairs), mean loss {sum(losses)/len(losses):.6f}',flush=True)
