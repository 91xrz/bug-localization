"""Build label-free single-route retrieval inputs from a pre-fix Python tree."""
from pathlib import Path

from blranker.retrieval import EXACT_BACKEND, require_exact_backend
from blranker.retrieval.ast_chunking import ASTChunker
from blranker.retrieval.candidates import test_role
from blranker.retrieval.embeddings import LocalEmbedder
from blranker.retrieval.vector import ExactCosineIndex


def collect_source_files(repository, settings):
    repository = Path(repository).resolve(strict=True)
    files, excluded_tests = {}, []
    for path in sorted(repository.rglob('*')):
        relative = path.relative_to(repository)
        if (not path.is_file() or path.suffix.lower() not in settings['extensions']
                or any(part in settings['exclude_directories'] for part in relative.parts)
                or path.stat().st_size > settings['max_file_bytes']):
            continue
        if not path.resolve().is_relative_to(repository):
            raise ValueError('Source symlink escapes the repository')
        relative_name = relative.as_posix()
        if settings.get('exclude_tests', True) and test_role(relative_name):
            excluded_tests.append(relative_name)
            continue
        files[relative_name] = path.read_bytes().decode('utf-8', errors='strict')
    return files, excluded_tests


def build_source(report, repository, embedder: LocalEmbedder, config):
    settings = config['retrieval']
    require_exact_backend(settings.get('backend', EXACT_BACKEND))
    if settings.get('rerank_prefix_mode', 'S3') != 'S3':
        raise ValueError('Single-route reranking requires S3 evidence')
    files, excluded_tests = collect_source_files(repository, settings)
    if not files:
        return {'status': 'ok', 'mode': 'single_route', 'report': report, 'query': report,
                'scores': {}, 'documents': [], 'excluded_test_files': excluded_tests,
                'retrieval_backend': EXACT_BACKEND, 'empty_reason': 'no_eligible_non_test_files'}
    route = settings.get('chunk_route', 'blagent_ast')
    if route != 'blagent_ast':
        raise ValueError('The public package supports the registered blagent_ast route')
    chunker = ASTChunker(embedder.tokenizer, settings)
    documents = [chunk for path, text in files.items()
                 for chunk in chunker.chunks(path, text, route)[0]]
    vectors = embedder.encode([document['index_text'] for document in documents])
    query_vector, query_info = embedder.query(report)
    scores = {path: [] for path in files}
    for document, score in zip(documents, ExactCosineIndex(vectors).score(query_vector), strict=True):
        scores[document['file_path']].append([document['chunk_id'], score])
    visible = query_info['embedding_text'].split('\nQuery: ', 1)[1]
    return {'status': 'ok', 'mode': 'single_route', 'report': report, 'query': visible,
            'scores': scores, 'documents': documents, 'excluded_test_files': excluded_tests,
            'retrieval_backend': EXACT_BACKEND}
