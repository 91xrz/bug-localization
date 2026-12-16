"""Fixed-A implementation-only control. No graph, extra query, or evaluation data."""
from .nof_reference import rank_nof


def rank_plain_clip(a, b, report, symbols):
    """Score UnionPlainClip from the original A and Q0 retrieval rows.

    Use only for tasks whose answer scope excludes test paths. A zero
    independent signal leaves the Q0 core and its cutoff unchanged.
    """
    zero = {row["file_path"]: 0.0 for row in b}
    return rank_nof(a, b, zero, (), report, symbols, scope="UnionClip")
