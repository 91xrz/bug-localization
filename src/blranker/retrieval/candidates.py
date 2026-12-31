"""SWE source-file filtering helpers."""


def test_role(path):
    parts = path.replace('\\', '/').lower().split('/')
    return any(part in {'test', 'tests', 'testing'} for part in parts[:-1]) or (
        parts[-1].startswith('test_') or parts[-1].endswith('_test.py'))
