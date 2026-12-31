"""Deterministic local exact-cosine scoring."""

import numpy as np


class ExactCosineIndex:
    def __init__(self, vectors):
        matrix = np.asarray(vectors, dtype=np.float64, order='C')
        if matrix.ndim != 2 or not all(matrix.shape) or not np.isfinite(matrix).all():
            raise ValueError('Invalid document vectors')
        self.matrix = matrix
        self.norms = np.sqrt(np.einsum('ij,ij->i', matrix, matrix, optimize=False))
        if not np.isfinite(self.norms).all() or np.any(self.norms <= 0):
            raise ValueError('Invalid document norm')

    def score(self, query_vector):
        query = np.asarray(query_vector, dtype=np.float64, order='C')
        if query.shape != (self.matrix.shape[1],) or not np.isfinite(query).all():
            raise ValueError('Invalid query vector')
        norm = np.sqrt(np.einsum('i,i->', query, query, optimize=False))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid query norm')
        dots = np.einsum('ij,j->i', self.matrix, query, optimize=False)
        return (dots / (self.norms * norm)).tolist()
