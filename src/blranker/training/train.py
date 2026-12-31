"""Single E5 supervision and Q/V LoRA training."""
from pathlib import Path
import random

from blranker.config import write_json
from blranker.data import sha256_file
from blranker.pipeline import is_single_a, validate_input
from blranker.reranking.evidence import rerank_document_text
from blranker.reranking.fusion import file_max, select_pairs
from blranker.reranking.inference import score_texts
from blranker.reranking.model import LocalReranker
from .adapter import adapter_params, install
from .examples import encode_report
from .objective import mixed_update, training_scale


def _report_key(row):
    return f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"


def _validate_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty training report list')
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('input'), dict):
            raise ValueError('Every training row needs a retrieval input')
        if not is_single_a(row['input']):
            raise ValueError('Training accepts single-route inputs only')
        validate_input(row['input'])
        if not isinstance(row.get('gold'), list) or not row['gold']:
            raise ValueError('Every training row needs changed-file labels')
    return rows


def prepare_supervision(rows, model_config, train_config, project_root):
    """Score base and teacher evidence after candidate construction is complete."""
    rows = _validate_rows(rows)
    result = [dict(row) for row in rows]
    base_config = dict(model_config, batch_size=train_config.get('base_batch_size', 16))
    base_model = LocalReranker(project_root, base_config)
    for row in result:
        inp = row['input']
        if inp['status'] == 'failed' or not inp['paths']:
            row['base_scores'] = {}
            continue
        chunks = score_texts(base_model, inp['query'],
                             [rerank_document_text(document) for document in inp['documents']])
        _, row['base_scores'] = file_max(inp['paths'], inp['documents'], chunks)
    del base_model

    teacher_config = dict(model_config, model_path=train_config['teacher'],
                          batch_size=train_config.get('teacher_batch_size', 8))
    teacher_model = LocalReranker(project_root, teacher_config)
    for row in result:
        inp = row['input']
        if inp['status'] == 'failed' or not inp['paths']:
            row['pairs'] = []
            row['teacher_scores'] = {}
            continue
        order = sorted(inp['paths'], key=lambda path: -row['base_scores'][path])
        pairs = select_pairs(_report_key(row), order, row['gold'], train_config['pair_seed'])
        row['pairs'] = pairs
        if not pairs:
            row['teacher_scores'] = {}
            continue
        needed = {pair[field] for pair in pairs for field in ('left', 'right')}
        documents = [document for document in inp['documents'] if document['file_path'] in needed]
        scores = score_texts(teacher_model, inp['query'],
                             [rerank_document_text(document) for document in documents])
        _, row['teacher_scores'] = file_max(sorted(needed), documents, scores)
    del teacher_model
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return result


def train_adapter(rows, model_config, train_config, output, project_root):
    import torch
    from safetensors.torch import save_file

    rows = _validate_rows(rows)
    if train_config.get('objective', 'mixed') != 'mixed':
        raise ValueError('The public package exposes the registered mixed E5 objective only')
    if train_config['epochs'] < 1 or train_config['learning_rate'] <= 0:
        raise ValueError('Invalid training configuration')

    reranker = LocalReranker(project_root, model_config)
    groups, margins = {}, []
    for row in rows:
        inp = row['input']
        if inp['status'] == 'failed' or not inp['paths'] or not row.get('pairs'):
            continue
        order = sorted(inp['paths'], key=lambda path: -row['base_scores'][path])
        pairs = select_pairs(_report_key(row), order, row['gold'], train_config['pair_seed'])
        if pairs != row['pairs']:
            raise ValueError('Training pairs changed between supervision and fitting')
        needed = {pair[field] for pair in pairs for field in ('left', 'right')}
        teacher = {path: row['teacher_scores'][path] for path in needed}
        groups[_report_key(row)] = encode_report(
            reranker, inp, pairs, row['gold'], model_config['max_tokens'], teacher)
        margins.extend((row['base_scores'][pair['left']] - row['base_scores'][pair['right']],
                        teacher[pair['left']] - teacher[pair['right']]) for pair in pairs)
    if not groups:
        raise ValueError('No eligible training reports produced pairs')
    scale = train_config.get('scale')
    computed_scale = training_scale(margins)
    if scale is not None and abs(scale - computed_scale) > 1e-8:
        raise ValueError('Configured scale differs from current supervision')
    scale = computed_scale if scale is None else scale
    total_pairs = sum(len(group['pairs']) for group in groups.values())
    protocol = dict(train_config, objective='mixed', scale=scale,
                    eligible_reports=len(groups), pair_count=total_pairs,
                    mode='single_route', retrieval_backend='local_exact_cosine')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Training output is not empty {output}')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'protocol.json', protocol)

    torch.manual_seed(train_config['seed'])
    targets = install(reranker.model, train_config['rank'], train_config['alpha'])
    params = adapter_params(reranker.model)
    if train_config.get('gradient_checkpointing', True):
        reranker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        reranker.model.enable_input_require_grads()
    reranker.model.config.use_cache = False
    reranker.model.train()
    optimizer = torch.optim.AdamW(params.values(), lr=train_config['learning_rate'],
                                  weight_decay=train_config['weight_decay'])
    order = list(groups)
    for epoch in range(1, train_config['epochs'] + 1):
        shuffled = list(order)
        random.Random(train_config['seed'] + 1000003 * epoch).shuffle(shuffled)
        losses = []
        for start in range(0, len(shuffled), train_config['accumulate_reports']):
            keys = shuffled[start:start + train_config['accumulate_reports']]
            optimizer.zero_grad(set_to_none=True)
            for key in keys:
                losses.append(mixed_update(reranker, groups[key], train_config['microbatch_tokens'], len(keys), scale, train_config['eta'], False)[0])
            torch.nn.utils.clip_grad_norm_(params.values(), train_config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
        folder = output / f'epoch{epoch}'
        folder.mkdir()
        save_file({key: value.detach().cpu().contiguous() for key, value in params.items()},
                  str(folder / 'adapter.safetensors'))
        write_json(folder / 'adapter_config.json', {
            'format': 'c_lora_qv_v1', 'rank': train_config['rank'], 'alpha': train_config['alpha'],
            'targets': targets, 'base_files_sha256': reranker.identity['files_sha256'],
            'instruction': reranker.config['instruction'],
            'adapter_sha256': sha256_file(folder / 'adapter.safetensors'),
            'protocol_sha256': sha256_file(output / 'protocol.json')})
        write_json(folder / 'training.json', {
            'epoch': epoch, 'seed': train_config['seed'], 'objective': 'mixed',
            'reports': len(groups), 'pairs': total_pairs, 'scale': scale,
            'mean_loss': sum(losses) / len(losses)})
        print(f'Epoch {epoch}: {len(groups)} reports, {total_pairs} pairs', flush=True)
    return output
