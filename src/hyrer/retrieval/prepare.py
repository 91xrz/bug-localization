"""Prepare fresh label-free AST64 similarities from a pre-fix source tree."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from hyrer.paths import ROOT
from . import EXACT_BACKEND, require_exact_backend
from .ast_chunking import ASTChunker
from .candidates import test_role
from .embeddings import LocalEmbedder
from .vector import ExactCosineIndex


def collect_source_files(repository, settings, *, exclude_tests=False):
    """Enumerate eligible repository files; optionally exclude test paths before reading."""
    repository = Path(repository).resolve(strict=True)
    files, excluded_tests = {}, []
    for path in sorted(repository.rglob('*')):
        relative = path.relative_to(repository)
        if (not path.is_file() or path.suffix.lower() not in settings['extensions']
                or any(p in settings['exclude_directories'] for p in relative.parts)
                or path.stat().st_size > settings['max_file_bytes']):
            continue
        if not path.resolve().is_relative_to(repository):
            raise ValueError('Source symlink escapes the pre-fix tree: ' + str(relative))
        rel = relative.as_posix()
        if exclude_tests and test_role(rel):
            excluded_tests.append(rel)
            continue
        files[rel] = path.read_bytes().decode('utf-8', errors='replace' if path.suffix.lower() == '.java' else 'strict')
    return files, excluded_tests


@dataclass
class SingleAIndex:
    """A ready pre-fix index shared by preprocessing and online measurements."""
    embedder: LocalEmbedder
    paths: list
    documents: list
    vectors: ExactCosineIndex | None
    excluded_tests: list

    def search(self, report, *, timings=None):
        if not isinstance(report, str) or not report.strip():
            raise ValueError('The original report must be nonempty')
        started = perf_counter()
        query_vector, query = self.embedder.query(report, use_cache=timings is None)
        if timings is not None:
            timings['query_seconds'] = perf_counter() - started
        visible_report = query['embedding_text'].split('\nQuery: ', 1)[1]
        scores = {p: [] for p in self.paths}
        source = dict(status='ok', mode='single_route', excluded_test_files=self.excluded_tests,
                      report=report, query=visible_report, scores=scores, documents=self.documents,
                      retrieval_backend=EXACT_BACKEND)
        if self.vectors is None:
            source['empty_reason'] = 'no_eligible_non_test_files'
        else:
            for doc, score in zip(self.documents, self.vectors.score(query_vector), strict=True):
                scores[doc['file_path']].append([doc['chunk_id'], score])
        return source


@contextmanager
def single_a_index(repository, config):
    settings = config['retrieval']
    require_exact_backend(settings.get('backend', EXACT_BACKEND))
    if settings.get('rerank_prefix_mode', 'S3') != 'S3':
        raise ValueError('Single A requires S3 reranking evidence')
    files, excluded = collect_source_files(repository, settings, exclude_tests=True)
    with closing(LocalEmbedder(ROOT, settings)) as embedder:
        route = settings.get('chunk_route', 'blagent_ast')
        chunker = ASTChunker(embedder.tokenizer, settings)
        documents = [chunk for path, text in files.items()
                     for chunk in chunker.chunks(path, text, route)[0]]
        vectors = ExactCosineIndex(embedder.encode([d['index_text'] for d in documents])) if documents else None
        yield SingleAIndex(embedder, list(files), documents, vectors, excluded)


def prepare_single_source(report, repository, config):
    """Build the same index and score the same query for any dataset split."""
    if not isinstance(report, str) or not report.strip():
        raise ValueError('The original report must be nonempty')
    with single_a_index(repository, config) as index:
        return index.search(report)


def prepare_source(report, repository, config, *, hypothesis=None):
    import json
    import hashlib
    from hyrer.hypothesis.generation import Generator, parse_hypothesis
    from .structure import definitions
    from .vector import retrieve, retrieve_exact
    if not isinstance(report, str) or not report.strip():
        raise ValueError('The original report must be nonempty')
    repository = Path(repository).resolve(strict=True)
    settings = config['retrieval']
    files, _ = collect_source_files(repository, settings, exclude_tests=False)
    if not files:
        raise ValueError('No eligible source files in the pre-fix tree')
    if hypothesis is None:
        generated = Generator(config['hypothesis']).generate(report)
        if generated['generation_error']:
            raise ValueError('Hypothesis generation failed: '+generated['generation_error'])
        hypothesis = generated['hypothesis']
    else:
        hypothesis = parse_hypothesis(json.dumps(hypothesis), True)
    backend = settings.get('backend', 'elasticsearch')
    if backend not in (EXACT_BACKEND, 'elasticsearch'):
        raise ValueError('Unknown retrieval backend: ' + str(backend))
    embedder = LocalEmbedder(ROOT, settings)
    try:
        chunker = ASTChunker(embedder.tokenizer, settings)
        documents = [chunk for path,text in files.items()
                     for chunk in chunker.chunks(path,text,'blagent_ast')[0]]
        vectors = embedder.encode([d['index_text'] for d in documents])
        a, query = embedder.query(report)
        b, _ = embedder.query('\n'.join(hypothesis[f] for f in ('context','functionality','logic')))
        inventory = [dict(file_path=p) for p in files]
        if backend == EXACT_BACKEND:
            ar = retrieve_exact(inventory,documents,vectors,a)['chunk_scores']
            br = retrieve_exact(inventory,documents,vectors,b)['chunk_scores']
            backend_name = EXACT_BACKEND
        else:
            from elasticsearch import Elasticsearch
            identity = dict(repository=repository.name,route='blagent_ast',model_fingerprint=embedder.fingerprint,
                            commit=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
            with Elasticsearch(settings['endpoint'],request_timeout=120) as client:
                if client.info()['cluster_name'] != settings['cluster_name']:
                    raise ValueError('Unexpected Elasticsearch cluster')
                ar = retrieve(client,inventory,documents,vectors,a,identity)['chunk_scores']
                br = retrieve(client,inventory,documents,vectors,b,identity)['chunk_scores']
            backend_name = 'elasticsearch_exact_cosine'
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
                    retrieval_backend=backend_name)
    finally:
        embedder.close()
