"""Prepare fresh label-free AST64 similarities from a pre-fix source tree."""
from pathlib import Path

from hyrer.paths import ROOT
from hyrer.hypothesis.generation import Generator, parse_hypothesis
from .ast_chunking import ASTChunker
from .embeddings import LocalEmbedder
from .structure import definitions


def prepare_source(report, repository, config, *, hypothesis=None):
    import json
    import hashlib
    from elasticsearch import Elasticsearch
    from .vector import retrieve
    if not isinstance(report, str) or not report.strip():
        raise ValueError('The original report must be nonempty')
    repository = Path(repository).resolve(strict=True)
    settings = config['retrieval']
    files = {}
    for path in sorted(repository.rglob('*')):
        relative = path.relative_to(repository)
        if (not path.is_file() or path.suffix.lower() not in settings['extensions']
                or any(p in settings['exclude_directories'] for p in relative.parts)
                or path.stat().st_size > settings['max_file_bytes']):
            continue
        if not path.resolve().is_relative_to(repository):
            raise ValueError('Source symlink escapes the pre-fix tree: '+str(relative))
        files[relative.as_posix()] = path.read_bytes().decode('utf-8', errors='replace' if path.suffix.lower()=='.java' else 'strict')
    if not files:
        raise ValueError('No eligible source files in the pre-fix tree')
    if hypothesis is None:
        generated = Generator(config['hypothesis']).generate(report)
        if generated['generation_error']:
            raise ValueError('Hypothesis generation failed: '+generated['generation_error'])
        hypothesis = generated['hypothesis']
    else:
        hypothesis = parse_hypothesis(json.dumps(hypothesis), True)
    embedder = LocalEmbedder(ROOT, settings)
    try:
        chunker = ASTChunker(embedder.tokenizer, settings)
        documents = [chunk for path,text in files.items()
                     for chunk in chunker.chunks(path,text,'blagent_ast')[0]]
        vectors = embedder.encode([d['embedding_text'] for d in documents])
        a, query = embedder.query(report)
        b, _ = embedder.query('\n'.join(hypothesis[f] for f in ('context','functionality','logic')))
        identity = dict(repository=repository.name,route='blagent_ast',model_fingerprint=embedder.fingerprint,
                        commit=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
        with Elasticsearch(settings['endpoint'],request_timeout=120) as client:
            if client.info()['cluster_name'] != settings['cluster_name']:
                raise ValueError('Unexpected Elasticsearch cluster')
            inventory = [dict(file_path=p) for p in files]
            ar = retrieve(client,inventory,documents,vectors,a,identity)['chunk_scores']
            br = retrieve(client,inventory,documents,vectors,b,identity)['chunk_scores']
        scores = {path:[] for path in files}
        for doc,sa,sb in zip(documents,ar,br,strict=True):
            scores[doc['file_path']].append([doc['chunk_id'],sa['cosine_similarity'],sb['cosine_similarity']])
        visible_report = query['embedding_text'].split('\nQuery: ',1)[1]
        symbols = {}
        for path,text in files.items():
            if path.endswith('.py'):
                symbols[path] = sorted(definitions(text))
            else:
                from .declarations import extract_symbols
                symbols[path] = sorted(extract_symbols(path,text,language_overrides=settings['language_overrides']).names)
        return dict(status='ok',report=report,query=visible_report,hypothesis=hypothesis,
                    scores=scores,documents=documents,
                    symbols=symbols,
                    retrieval_backend='elasticsearch_exact_cosine')
    finally:
        embedder.close()
