"""Python AST packing with source and token-budget safeguards."""

import bisect

from blranker.retrieval.chunking import PythonChunker
from blranker.retrieval.languages import CLASS_NODES, FUNCTION_NODES, language_for_path, parser_for_language


def ast_ranges(root, raw, max_chars):
    """Recursively pack adjacent AST children and preserve every source byte."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError('ast_max_chars must be a positive integer')

    def leaf(start, end, reason):
        text = raw[start:end].decode('utf-8')
        result, position = [], start
        for offset in range(0, len(text), max_chars):
            stop = position + len(text[offset:offset + max_chars].encode('utf-8'))
            result.append((position, stop, reason))
            position = stop
        return result

    def visit(node, start, end, depth=0):
        children = [child for child in node.children if child.end_byte > child.start_byte]
        if not children or depth >= 200:
            return leaf(start, end, 'ast_oversized_leaf' if not children else 'ast_depth_fallback')
        result, current, previous = [], start, start
        for child in children:
            child_size = len(raw[child.start_byte:child.end_byte].decode('utf-8'))
            if child_size > max_chars:
                if previous > current:
                    result.append((current, previous, 'ast_recursive'))
                result.extend(visit(child, previous, child.end_byte, depth + 1))
                current = child.end_byte
            elif len(raw[current:child.end_byte].decode('utf-8')) > max_chars:
                if previous > current:
                    result.append((current, previous, 'ast_recursive'))
                current = previous
            previous = child.end_byte
        if current < end:
            if len(raw[current:end].decode('utf-8')) <= max_chars:
                result.append((current, end, 'ast_recursive'))
            else:
                result.extend(leaf(current, end, 'ast_gap_character_boundary'))
        return result

    result = visit(root, 0, len(raw)) if raw else [(0, 0, 'ast_empty')]
    if ''.join(raw[start:end].decode('utf-8') for start, end, _ in result).encode('utf-8') != raw:
        raise ValueError('AST ranges do not reconstruct the complete source')
    return result


def syntax_context(tree, raw):
    scopes, methods, points, boundaries = [], [], [], {0, len(raw)}
    stack = [(tree.root_node, [], False)]
    while stack:
        node, classes, inside_function = stack.pop()
        is_class = node.type in CLASS_NODES['python']
        is_function = node.type in FUNCTION_NODES['python']
        child_classes = classes
        if is_class or is_function:
            name_node = node.child_by_field_name('name')
            name = raw[name_node.start_byte:name_node.end_byte].decode('utf-8') if name_node else '<anonymous>'
            body = node.child_by_field_name('body')
            signature_end = body.start_byte if body is not None else node.end_byte
            signature = raw[node.start_byte:signature_end].decode('utf-8').rstrip()
            scopes.append({'kind': 'class_definition' if is_class else 'function_definition',
                           'name': name, 'classes': list(classes), 'signature': signature,
                           'start': node.start_byte, 'end': node.end_byte})
            points.append((node.start_point[0] + 1, 3 if is_class else 5))
            if is_class:
                child_classes = classes + [name]
            elif not inside_function:
                start = node.parent.start_byte if node.parent is not None and node.parent.type == 'decorated_definition' else node.start_byte
                methods.append((start, node.end_byte))
        if (is_class or is_function or node.type.endswith('_statement')
                or node.type in ('decorated_definition', 'comment')):
            boundaries.update((node.start_byte, node.end_byte))
        for child in reversed(node.named_children):
            stack.append((child, child_classes, inside_function or is_function))
    return scopes, methods, points, sorted(boundaries)


class ASTChunker(PythonChunker):
    """Pack Python source by AST structure and preserve the original text."""

    def chunks(self, path, content, route='blagent_ast'):
        if route != 'blagent_ast':
            raise ValueError('The public package supports the blagent_ast route only')
        language = language_for_path(path, self.config.get('language_overrides', {}))
        raw = content.encode('utf-8')
        tree = parser_for_language(language).parse(raw)
        scopes, _, _, boundaries = syntax_context(tree, raw)
        initial = ast_ranges(tree.root_node, raw, self.config.get('ast_max_chars', 1500))
        chunks, parents = [], []
        for parent_id, (start, end, kind) in enumerate(initial):
            parents.append({'parent_id': parent_id, 'start_byte': start,
                            'end_byte': end, 'kind': kind})
            position = start
            while position < end or (start == end and not chunks):
                stop, split_reason = end, None
                prefix, _, _ = self.prefix(path, scopes, position, stop)
                text = raw[position:stop].decode('utf-8')
                if self.token_count(prefix + '\n\n' + text) > self.config['max_tokens']:
                    safe = boundaries[bisect.bisect_right(boundaries, position):bisect.bisect_right(boundaries, end)]
                    lo, hi, stop = 0, len(safe), position
                    reserve = self.config['prefix_max_tokens'] + 8
                    while lo < hi:
                        mid = (lo + hi) // 2
                        piece = raw[position:safe[mid]].decode('utf-8')
                        if len(self.tokenizer.encode(piece, add_special_tokens=False)) + reserve <= self.config['max_tokens']:
                            stop, lo = safe[mid], mid + 1
                        else:
                            hi = mid
                    split_reason = 'statement_boundary'
                    if stop == position:
                        offsets = self.tokenizer(text[:8192], add_special_tokens=False,
                                                 return_offsets_mapping=True)['offset_mapping']
                        if not offsets:
                            raise ValueError('Tokenizer returned no offsets for oversized source')
                        chars = offsets[min(len(offsets), self.config['max_tokens']) - 1][1]
                        piece = text[:8192][:chars]
                        while len(self.tokenizer.encode(piece, add_special_tokens=False)) + reserve > self.config['max_tokens']:
                            piece = piece[:-1]
                        if not piece:
                            raise ValueError('No room for one complete source character')
                        stop = position + len(piece.encode('utf-8'))
                        split_reason = 'oversized_statement_token_boundary'
                chunk = self._make_chunk(path, raw, scopes, route, parent_id, position, stop)
                chunk.update(language=language, kind=kind, parse_has_error=tree.root_node.has_error,
                             parse_status='recovered' if tree.root_node.has_error else 'parsed',
                             split_reason=split_reason,
                             body_tokens=len(self.tokenizer.encode(chunk['code'], add_special_tokens=False)))
                chunks.append(chunk)
                position = stop
                if start == end:
                    break
        if ''.join(chunk['code'] for chunk in chunks) != content:
            raise ValueError('AST chunking changed or dropped source content: ' + path)
        return chunks, parents
