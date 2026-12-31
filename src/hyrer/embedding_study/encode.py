"""Encode the identical query bodies and S3 inputs with each encoder's retrieval convention."""
import argparse
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
from time import monotonic

import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from hyrer.single.common import check, save
from hyrer.single.vectors import matrix_file

from . import BASE, PARTS

NOMIC = BASE/'models/nomic-embed-text-v1'
NOMIC_REVISION = '3ac47f125a41961d13b397d0332866be2f9152e1'
NOMIC_FILES = {
    'model.safetensors': '47e396424a085a613034450cd4bf9e8acfb568b19089ae1c5c4e7051ae286877',
    'config.json': '913351bb022df8c2b332dc955145dea342380b162d532af756b3bdba3b3a1cfb',
    'tokenizer_config.json': 'd7e0000bcc80134debd2222220427e6bf5fa20a669f40a0d0d1409cc18e0a9bc',
    'tokenizer.json': 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
    'special_tokens_map.json': 'b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}
SHARD = 8192
BATCH = 96


def load(model):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if model == 'codex':
        from hyrer.baselines.genloc_embedding import CodeXEmbed
        encoder = CodeXEmbed(ROOT, dict(device='cuda:0', dtype='bfloat16', embedding_batch_size=BATCH))
        encoder.load_model()
        check(encoder.manifest['model_revision'] == 'cb950dc80d677c6fdc00f56c8ddd20ca2642c59e',
              'CodeXEmbed revision')
        encoder.database.close()
        return encoder.tokenizer, encoder.model, encoder.manifest
    check(model == 'nomic', model)
    for filename, expected in NOMIC_FILES.items():
        check(sha256_file(NOMIC/filename) == expected, filename)
    tokenizer = AutoTokenizer.from_pretrained(NOMIC, local_files_only=True, trust_remote_code=False)
    network, info = AutoModel.from_pretrained(
        NOMIC, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation='sdpa', output_loading_info=True)
    check(not any(info.values()), info)
    return tokenizer, network.cuda().eval(), dict(model_revision=NOMIC_REVISION, files_sha256=NOMIC_FILES)


def prefix(model, part):
    if model == 'nomic':
        return 'search_query: ' if part == 'queries' else 'search_document: '
    return ''


def embed(model, tokenizer, network, texts):
    import torch
    from torch.nn.functional import normalize

    # Sort within a shard to limit padding, then scatter back to the shared catalog order.
    tokens = tokenizer(texts, add_special_tokens=True, padding=False, truncation=False,
                       return_attention_mask=False, return_token_type_ids=False)['input_ids']
    lengths = list(map(len, tokens))
    check(max(lengths) <= 8192 and all(t[0] == tokenizer.cls_token_id and
          t[-1] == tokenizer.sep_token_id for t in tokens), 'Invalid input length or boundary')
    order = sorted(range(len(texts)), key=lengths.__getitem__)
    vectors = np.empty((len(texts), network.config.hidden_size), np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH):
            group = order[start:start+BATCH]
            width = (lengths[group[-1]]+7)//8*8
            ids = np.full((len(group), width), tokenizer.pad_token_id, dtype=np.int64)
            for i, j in enumerate(group):
                ids[i, :lengths[j]] = tokens[j]
            lens = torch.tensor([lengths[j] for j in group], device='cuda')
            mask = torch.arange(width, device='cuda')[None, :] < lens[:, None]
            hidden = network(input_ids=torch.from_numpy(ids).cuda(), attention_mask=mask.long()).last_hidden_state
            if model == 'nomic':
                pooled = (hidden * mask.unsqueeze(-1)).sum(1, dtype=torch.float32) / lens[:, None]
            else:
                pooled = hidden[:, 0].float()
            vectors[group] = normalize(pooled, dim=1).cpu().numpy()
    check(np.all(np.abs(np.linalg.norm(vectors, axis=1)-1) < 1e-4), model)
    return vectors, dict(max_tokens=max(lengths), tokens=sum(lengths), over512=sum(n > 512 for n in lengths))


def inputs(part):
    if part == 'queries':
        data = read_json(BASE/'queries.json.gz')
        bodies = [r['body'] for r in data]
        return digest(bodies), len(bodies), iter(bodies)
    source = BASE/part/'texts.jsonl'
    meta = read_json(BASE/part/'complete.json')
    check(sha256_file(source) == meta['texts'], source)
    def stream():
        with source.open() as lines:
            for line in lines:
                yield json.loads(line)
    return meta['texts'], meta['count'], stream()


def write(model, part, tokenizer, network, identity):
    folder = BASE/model/part
    fingerprint, n, texts = inputs(part)
    context = digest([identity, part, fingerprint, prefix(model, part)])
    started = monotonic()
    shards = []
    for offset in range(0, n, SHARD):
        batch = [prefix(model, part) + s for s in islice(texts, SHARD)]
        check(len(batch) == min(SHARD, n-offset), part)
        path = folder/f'{offset:06d}.npy'
        meta = path.with_suffix('.json')
        if meta.exists():
            row = read_json(meta)
            check(row['context'] == context and row['sha256'] == sha256_file(path)
                  and row['offset'] == offset, meta)
        else:
            vectors, stats = embed(model, tokenizer, network, batch)
            row = dict(context=context, offset=offset, count=len(batch), sha256=matrix_file(path, vectors), **stats)
            save(meta, row)
        shards.append(row)
        print(model, part, offset+len(batch), '/', n, 'max', row['max_tokens'],
              'seconds', round(monotonic()-started, 2), flush=True)
    check(next(texts, None) is None, part)
    save(folder/'complete.json', dict(model=model, inputs=fingerprint, count=n, shards=shards,
         identity=identity, context=context, prefix=prefix(model, part)))


if __name__ == '__main__':
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=('nomic', 'codex'))
    p.add_argument('parts', choices=('queries', *PARTS), nargs='+')
    args = p.parse_args()
    tok, net, manifest = load(args.model)
    identity = dict(assets=manifest, batch=BATCH, shard=SHARD, dtype=str(next(net.parameters()).dtype),
                    gpu=torch.cuda.get_device_name(), code=sha256_file(Path(__file__)),
                    libraries={pkg: version(pkg) for pkg in ('transformers', 'torch', 'tokenizers')})
    print(identity, flush=True)
    for part in args.parts:
        write(args.model, part, tok, net, identity)
