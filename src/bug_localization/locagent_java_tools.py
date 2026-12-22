"""Bind fixed LocAgent search, content, traversal and ranking routines to a Java graph."""
from __future__ import annotations

import ast
import collections
from collections import Counter, defaultdict
from copy import deepcopy
import fnmatch
from functools import lru_cache
import hashlib
import json
import logging
import re
from types import SimpleNamespace

import networkx as nx
import numpy as np

from .locagent_java_graph import build_graph, graph_receipt
from .locagent_java_index import parse_java
from .recovery.common import ROOT, read, require
from .rghr import test_role

CFG = read(ROOT / 'configs/experiments/locagent_ghrb.json')
UPSTREAM = ROOT / CFG['author_source']
SOURCES = ['dependency_graph/build_graph.py', 'dependency_graph/traverse_graph.py',
           'plugins/location_tools/repo_ops/repo_ops.py', 'plugins/location_tools/utils/util.py',
           'plugins/location_tools/utils/result_format.py', 'plugins/location_tools/retriever/fuzzy_retriever.py',
           'util/process_output.py']
SOURCES += ['util/runtime/' + name + '.py' for name in
            ('function_calling', 'fn_call_converter', 'content_tools', 'structure_tools', 'finish')]
SOURCES += ['util/prompts/pipelines/auto_search_prompt.py', 'util/prompts/general_prompt.py']
# Only named definitions are compiled from the fixed source bundle. No upstream setup,
# repository checkout, benchmark access, generated code or switch to remote inference.
DEFINITIONS = {
    1: 'wrap_code_snippet RepoEntitySearcher RepoDependencySearcher traverse_tree_structure',
    2: ('get_current_repo_modules get_graph_entity_searcher get_graph_dependency_searcher get_graph '
        'get_module_name_by_line_num get_code_block_by_line_nums parse_node_id search_entity_in_global_dict '
        'search_entity merge_query_results rank_and_aggr_query_results search_code_snippets get_entity_contents '
        'bm25_module_retrieve _validate_graph_explorer_inputs explore_tree_structure'),
    3: 'find_matching_files_from_list merge_intervals',
    4: 'QueryInfo QueryResult',
    5: 'fuzzy_retrieve_from_graph_nodes',
    6: 'parse_raw_loc_output extract_python_file_path merge_sample_locations'
}


@lru_cache(maxsize=1)
def author_definitions():
    raw = [(UPSTREAM / name).read_bytes() for name in SOURCES]
    require(hashlib.sha256(b''.join(raw)).hexdigest() == CFG['author_files_sha256'],
            'LocAgent source differs from the pinned commit')
    codes = []
    for i, names in DEFINITIONS.items():
        path = str(UPSTREAM / SOURCES[i])
        # Keep leading dots in legal Java paths such as .mvn/wrapper/.
        source = raw[i].decode().replace('.py', '.java').replace(".strip().strip('.')", ".strip().rstrip('.')")
        tree = ast.parse(source, filename=path)
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in names.split()]
        require(len(tree.body) == len(names.split()), 'Missing LocAgent definitions')
        codes.append(compile(tree, path, 'exec'))
    return codes


def java_protocol(audit):
    author_definitions()
    base = audit.author_protocol(UPSTREAM)
    bound = (json.dumps(base).replace('.py', '.java').replace('Python', 'Java')
             .replace('__init__', 'constructor').replace('about 5 files', '10 distinct non-test Java files'))
    protocol = json.loads(bound)
    require('10 distinct non-test Java files' in protocol['task'] and protocol['stop'] == ['</function'],
            'Unexpected LocAgent instructions')
    return protocol


def skeleton(code):
    declarations = parse_java(code)['items']
    return '\n'.join('    ' * d['id'].count('.') + d['signature'] for d in declarations)


def is_test(ident):
    return test_role(ident.split(':')[0])


def java_chunks(doc):
    """Use method/type boundaries near 500 lexical tokens, breaking long bodies by line."""
    code = doc['code'].split('\n')
    boundaries = {record['start'] for record in doc['items']}
    start, size = 1, 0
    for i, line in enumerate(code, 1):
        count = len(re.findall(r'\w+|[^\s\w]', line))
        if size and ((i in boundaries and size >= CFG['chunk_target']) or size + count > CFG['chunk_limit']):
            yield start, i-1, '\n'.join(code[start-1:i-1])
            start, size = i, 0
        size += count
    if size:
        yield start, len(code), '\n'.join(code[start-1:])


class KeywordSearch:
    """Same BM25s scoring and English stemming as the LocAgent retriever, stable score ties."""

    def __init__(self, texts):
        import bm25s
        import Stemmer
        self.tokenize = lambda corpus, ids: bm25s.tokenize(corpus, return_ids=ids, stopwords='english',
                                                          stemmer=Stemmer.Stemmer('english'), show_progress=False)
        self.index = bm25s.BM25()
        self.index.index(self.tokenize(texts, True), show_progress=False)

    def top(self, term, k):
        tokens = self.tokenize([term], False)[0]
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind='stable')[:k] if scores[i] > 0]


class JavaTools:
    """Each report has a separate namespace for the author's per-issue module globals."""

    def __init__(self, docs):
        from rapidfuzz import process, fuzz
        self.docs = docs
        self.graph, names = build_graph(docs, CFG['global_match_limit'])
        self.proof = graph_receipt(self.graph, docs)
        self.nodes = list(self.graph)
        self.entities = self.content = None
        self.spans = []
        namespace = dict(nx=nx, collections=collections, Counter=Counter, defaultdict=defaultdict, re=re,
                         deepcopy=deepcopy, fnmatch=fnmatch, process=process, fuzz=fuzz, logging=logging,
                         NODE_TYPE_DIRECTORY='directory', NODE_TYPE_FILE='file', NODE_TYPE_CLASS='class',
                         NODE_TYPE_FUNCTION='function', EDGE_TYPE_CONTAINS='contains', is_test_file=is_test,
                         VALID_NODE_TYPES=['directory', 'file', 'class', 'function'],
                         VALID_EDGE_TYPES=['contains', 'inherits', 'invokes', 'imports'],
                         get_skeleton=skeleton, DP_GRAPH=self.graph, ALL_FILE=[dict(name=p) for p in docs],
                         ALL_CLASS=[], ALL_FUNC=[], build_module_retriever=lambda **kw: self,
                         bm25_content_retrieve=self.content_retrieve)
        for code in author_definitions():
            exec(code, namespace)
        searcher = namespace['RepoEntitySearcher'](self.graph)
        searcher._global_name_dict = names
        lower = defaultdict(list)
        for name, ids in names.items():
            lower[name.lower()].extend(ids)
        searcher._global_name_dict_lowercase = lower
        namespace.update(DP_GRAPH_ENTITY_SEARCHER=searcher,
                         DP_GRAPH_DEPENDENCY_SEARCHER=namespace['RepoDependencySearcher'](self.graph),
                         fuzzy_retrieve=namespace['fuzzy_retrieve_from_graph_nodes'])
        self.api = SimpleNamespace(**{key: value for key, value in namespace.items() if not key.startswith('_')})

    def retrieve(self, term):
        if self.entities is None:
            self.entities = KeywordSearch(self.nodes)
        return [SimpleNamespace(text=self.nodes[i], score=score)
                for i, score in self.entities.top(term, CFG['keyword_top_k'])]

    def content_retrieve(self, query_info, include_files=None):
        if self.content is None:
            texts = []
            for path, doc in self.docs.items():
                for start, end, text in java_chunks(doc):
                    self.spans.append((path, start, end))
                    texts.append(path + '\n' + text)
            self.content = KeywordSearch(texts)
        allowed = set(include_files or [])
        matches = []
        for i, _ in self.content.top(query_info.term, CFG['keyword_top_k']):
            path, start, end = self.spans[i]
            if not allowed or path in allowed:
                matches.append(self.api.QueryResult(query_info, 'code_snippet', nid=path, file_path=path,
                                                   start_line=start, end_line=end,
                                                   retrieve_src='Retrieved code content using keyword search (bm25).'))
        return matches[:5]

    def run(self, name, arguments):
        require(name in ('search_code_snippets', 'get_entity_contents', 'explore_tree_structure'),
                'Unsupported model tool')
        args = dict(arguments)
        for key in ('dependency_type_filter', 'entity_type_filter'):
            value = args.get(key)
            if isinstance(value, str):
                args[key] = json.loads(value.replace("'", '"'))
        if name == 'search_code_snippets':
            args.setdefault('file_path_or_pattern', '**/*.java')
        for key in ('entity_names', 'start_entities', 'search_terms', 'entity_type_filter', 'dependency_type_filter'):
            value = args.get(key)
            if value is not None and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise ValueError('Expected a list of strings for ' + key)
        if args.get('line_nums') is not None:
            args['line_nums'] = [int(n) for n in args['line_nums']]
        return getattr(self.api, name)(**args)

    def files(self, text):
        return self.api.parse_raw_loc_output(text, self.docs)[0]

    def fuse(self, paths):
        return self.api.merge_sample_locations(paths, [], [], ranking_method=CFG['ranking'])[0]
