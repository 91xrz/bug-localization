"""BLRanker single-route public implementation."""

FUSION_ID = 'b030_l1p5'
BETA = 0.30
PRIOR = 1.5
FUSION = {'head': 10, 'joint_weight': BETA, 'prior_weight': PRIOR}

__all__ = ['FUSION_ID', 'BETA', 'PRIOR', 'FUSION']
