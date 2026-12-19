"""Shared file-Max scoring primitives; no separate Joint student."""
import torch

def score_logits(reranker, ids):
    inputs = reranker.tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt')
    inputs = {k: v.to(reranker.model.device) for k, v in inputs.items()}
    values = reranker.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return values[:, reranker.yes_id[0]] - values[:, reranker.no_id[0]]

def file_maxima(scores, groups):
    # torch.max(dim=0) consistently assigns a tie to its first chunk.
    return torch.stack([scores[ix].max(dim=0).values for ix in groups])

def margin_mse(file_scores, pairs):
    if not pairs:
        raise ValueError('Every training report needs teacher pairs')
    left, right, targets = zip(*pairs)
    delta = file_scores[list(left)] - file_scores[list(right)]
    return (delta - file_scores.new_tensor(targets)).square().mean()
