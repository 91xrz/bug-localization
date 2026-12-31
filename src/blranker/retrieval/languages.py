"""Python-only Tree-sitter grammar registry for SWE-bench."""
from functools import lru_cache
from importlib import import_module
from pathlib import PurePosixPath

GRAMMARS = {'python': ('tree_sitter_python', 'language')}
EXTENSIONS = {'.py': 'python', '.pyi': 'python'}
CLASS_NODES = {'python': {'class_definition'}}
FUNCTION_NODES = {'python': {'function_definition'}}


def language_for_path(path, overrides=None):
    extension = PurePosixPath(path).suffix.lower()
    language = (overrides or {}).get(extension, EXTENSIONS.get(extension))
    if language not in GRAMMARS:
        raise ValueError('No Python AST grammar for ' + str(path))
    return language


@lru_cache(maxsize=None)
def parser_for_language(language):
    from tree_sitter import Language, Parser
    module, factory = GRAMMARS[language]
    try:
        grammar = getattr(import_module(module), factory)()
    except ImportError as error:
        raise ImportError('Install tree-sitter-python') from error
    return Parser(Language(grammar))
