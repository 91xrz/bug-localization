"""LocAgent graph schema with Java source spans and deterministic static edges."""
from collections import Counter, defaultdict
import hashlib

import networkx as nx

from .recovery.common import require


def build_graph(docs, global_match_limit=16):
    """Use the author's directory/file/class/function IDs, distinguishing overloaded methods."""
    graph = nx.MultiDiGraph()
    graph.add_node('/', type='directory')
    classes, qualified, packages, by_name = (defaultdict(list) for _ in range(4))
    methods, by_owner = defaultdict(list), defaultdict(list)
    items = {}

    def edge(a, b, kind):
        require(a in graph and b in graph, 'Graph edge missing endpoint')
        if not graph.has_edge(a, b, key=kind):
            graph.add_edge(a, b, key=kind, type=kind)

    for path, doc in docs.items():
        parent = '/'
        parts = path.split('/')
        for j in range(1, len(parts)):
            folder = '/'.join(parts[:j])
            if folder not in graph:
                graph.add_node(folder, type='directory')
                edge(parent, folder, 'contains')
            parent = folder
        graph.add_node(path, type='file', code=doc['code'])
        edge(parent, path, 'contains')
        by_name[parts[-1]].append(path)
        by_name[parts[-1][:-5]].append(path)
        lines = doc['code'].split('\n')
        for item in doc['items']:
            ident = path + ':' + item['id']
            owner = path + ':' + item['owner'] if item['owner'] else path
            kind, name = item['kind'], item['name']
            start, end = item['start'], item['end']
            require(ident not in graph and 1 <= start <= end <= len(lines), 'Invalid Java entity')
            graph.add_node(ident, type=kind, start_line=start, end_line=end, code='\n'.join(lines[start-1:end]))
            items[ident] = item
            edge(owner, ident, 'contains')
            by_name[name].append(ident)
            if kind == 'class':
                classes[name].append(ident)
                qualified[(doc['package'] + '.' + item['id']).lstrip('.')].append(ident)
                packages[doc['package']].append(ident)
            else:
                methods[name].append(ident)
                by_owner[owner, name].append(ident)

    # Prefer explicit scope over names. Bound the ambiguous global fallback for common Java APIs.
    def bounded(values):
        return values if len(values) <= global_match_limit else []

    for path, doc in docs.items():
        imported = defaultdict(list)
        wildcards = []
        for imp in doc['imports']:
            mod, _, leaf = imp.rpartition('.')
            if leaf == '*':
                wildcards.append(mod)
                targets = qualified.get(mod) or packages.get(mod, [])
            else:
                targets = qualified.get(imp, [])
                if not targets:
                    targets = [mid for owner in qualified.get(mod, []) for mid in by_owner.get((owner, leaf), [])]
                    if not targets:
                        targets = qualified.get(mod, [])
            for target in targets:
                edge(path, target, 'imports')
                imported[items[target]['name']].append(target)

        def resolve(name):
            local = path + ':' + name
            if local in items:
                return [local]
            if imported.get(name):
                return imported[name]
            same = qualified.get((doc['package'] + '.' + name).lstrip('.'))
            if same:
                return same
            wildcard = [n for pkg in wildcards for n in qualified.get(pkg + '.' + name, [])]
            return wildcard or bounded(classes.get(name, []))

        for item in doc['items']:
            ident = path + ':' + item['id']
            for base in item['bases']:
                for target in resolve(base):
                    if ident != target:
                        edge(ident, target, 'inherits')
            owner = ident if item['kind'] == 'class' else path + ':' + item['owner']
            scope = items.get(owner, {})
            for qualifier, name in dict.fromkeys(map(tuple, item['calls'])):
                if qualifier == 'new':
                    targets = resolve(name)
                else:
                    if qualifier in ('', 'this'):
                        owners = [owner]
                    elif qualifier == 'super':
                        owners = [n for base in scope.get('bases', []) for n in resolve(base)]
                    else:
                        typ = item['variables'].get(qualifier, scope.get('variables', {}).get(qualifier, qualifier))
                        owners = resolve(typ)
                    targets = [m for cls in owners for m in by_owner.get((cls, name), [])]
                    if not targets and not qualifier:
                        targets = imported.get(name) or resolve(name)
                    if not targets:
                        targets = bounded(methods.get(name, []))
                for target in targets:
                    edge(ident, target, 'invokes')
    return graph, by_name


def graph_receipt(graph, docs):
    h = hashlib.sha256()
    nodes, edges = Counter(), Counter()
    for node, data in graph.nodes(data=True):
        nodes[data['type']] += 1
        h.update(f'{node}\0{data["type"]}\0{data.get("start_line")}\0{data.get("end_line")}\n'.encode())
    for a, b, kind in graph.edges(keys=True):
        edges[kind] += 1
        h.update(f'{a}\0{b}\0{kind}\n'.encode())
    require(nodes['file'] == len(docs) and edges['contains'] == len(graph) - 1, 'Disconnected containment graph')
    return dict(nodes=dict(nodes), edges=dict(edges), structure_sha256=h.hexdigest(),
                syntax_error_files=sum(d['syntax_error'] for d in docs.values()))
