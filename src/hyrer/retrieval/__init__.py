"""HyRER retrieval."""

EXACT_BACKEND = 'local_exact_cosine'


def require_exact_backend(backend):
    if backend != EXACT_BACKEND:
        raise ValueError(f'Single A requires {EXACT_BACKEND}, got {backend!r}. Rebuild with --single-route.')
