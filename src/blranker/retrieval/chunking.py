"""Shared source-preserving prefix and token-budget helpers."""

import hashlib
import json


PREFIX_MODES = ('S0', 'S1', 'S2', 'S3')


def span_id(route, path, parent_id, start, stop):
    span = [route, path, parent_id, start, stop]
    return hashlib.sha256(json.dumps(span, ensure_ascii=False).encode()).hexdigest()


def format_prefix(clipped_fields, mode='S3'):
    if mode not in PREFIX_MODES:
        raise ValueError('Unknown prefix mode: ' + str(mode))
    if mode == 'S0':
        return ''
    lines = ['Path: ' + clipped_fields['path']]
    if mode in ('S2', 'S3'):
        lines.append('Class: ' + clipped_fields['class'])
    if mode == 'S3':
        lines.append('Signature: ' + clipped_fields['signature'])
    return '\n'.join(lines)


def format_chunk_text(prefix_text, body):
    return prefix_text + '\n\n' + body if prefix_text else body if body.strip() else '<empty>'


class PythonChunker:
    """Render Python chunks with the shared S3 structural prefix."""

    def __init__(self, tokenizer, config):
        self.tokenizer, self.config = tokenizer, config

    def token_count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    def prefix(self, path, scopes, start, end):
        functions = [s for s in scopes if s['kind'] == 'function_definition'
                     and s['start'] < end and s['end'] > start]
        classes = [s for s in scopes if s['kind'] == 'class_definition'
                   and s['start'] < end and s['end'] > start]
        class_names = list(dict.fromkeys('.'.join(s['classes'] + [s['name']]) for s in classes))
        class_names += ['.'.join(s['classes']) for s in functions if s['classes']]
        class_names = list(dict.fromkeys(class_names))
        signatures = list(dict.fromkeys(' '.join(s['signature'].split()) for s in functions))
        labels = ['Path: ', 'Class: ', 'Signature: ']
        values = [path, '; '.join(class_names) or '<module>', '; '.join(signatures) or '<none>']
        full = '\n'.join(label + value for label, value in zip(labels, values))
        if len(self.tokenizer.encode(full, add_special_tokens=False)) <= self.config['prefix_max_tokens']:
            clipped_fields = {'path': values[0], 'class': values[1], 'signature': values[2]}
            return full, False, {'classes': class_names, 'signatures': signatures,
                                 'full_prefix': full, 'clipped_fields': clipped_fields}
        values = [value[:256] for value in values]
        clipped = '\n'.join(label + value for label, value in zip(labels, values))
        while len(self.tokenizer.encode(clipped, add_special_tokens=False)) > self.config['prefix_max_tokens']:
            longest = max(range(3), key=lambda i: len(values[i]))
            if not values[longest]:
                raise ValueError('Prefix budget is too small for structural field labels')
            values[longest] = values[longest][:-1]
            clipped = '\n'.join(label + value for label, value in zip(labels, values))
        clipped_fields = {'path': values[0], 'class': values[1], 'signature': values[2]}
        return clipped, True, {'classes': class_names, 'signatures': signatures,
                               'full_prefix': full, 'clipped_fields': clipped_fields}

    def _make_chunk(self, path, raw, scopes, route, parent_id, start, stop):
        body = raw[start:stop].decode('utf-8')
        s3, clipped, structure = self.prefix(path, scopes, start, stop)
        mode = self.config.get('prefix_mode', 'S3')
        rerank_mode = self.config.get('rerank_prefix_mode', 'S3')
        prefix = format_prefix(structure['clipped_fields'], mode)
        index_text = format_chunk_text(prefix, body)
        rerank_text = format_chunk_text(format_prefix(structure['clipped_fields'], rerank_mode), body)
        tokens = self.token_count(index_text)
        if (tokens > self.config['max_tokens']
                or (mode != 'S3' and self.token_count(format_chunk_text(s3, body)) > self.config['max_tokens'])):
            raise ValueError('Chunk exceeds configured token budget')
        return dict(file_path=path, route=route, parent_id=parent_id,
                    chunk_id=span_id(route, path, parent_id, start, stop),
                    start_byte=start, end_byte=stop,
                    start_line=raw.count(b'\n', 0, start) + 1,
                    end_line=raw.count(b'\n', 0, max(start, stop - 1)) + 1,
                    code=body, structure=structure, prefix=prefix, prefix_mode=mode,
                    prefix_truncated=clipped, token_count=tokens,
                    prefix_tokens=len(self.tokenizer.encode(prefix, add_special_tokens=False)) if prefix else 0,
                    index_text=index_text, rerank_text=rerank_text, embedding_text=index_text)
