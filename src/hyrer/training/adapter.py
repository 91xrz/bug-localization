"""The Q/V LoRA format used by the frozen E5 checkpoint."""
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from hyrer.data.snapshot import sha256_file

class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device,
                                               dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                               dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return self.base(x) + update * self.scale

def install(model, rank, alpha):
    if rank < 1 or alpha <= 0 or any(isinstance(x, LowRankLinear) for x in model.modules()):
        raise ValueError("Invalid or already installed adapter")
    model.requires_grad_(False)
    replacements = [(name, module) for name, module in model.named_modules()
                    if name.split(".")[-1] in {"q_proj", "v_proj"} and isinstance(module, nn.Linear)]
    if not replacements:
        raise ValueError("Missing Q/V projections")
    for name, module in replacements:
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, LowRankLinear(module, rank, alpha))
    return [name for name, _ in replacements]

def adapter_params(model):
    return {k: p for k, p in model.named_parameters() if k.endswith((".lora_a", ".lora_b"))}

def load_adapter(reranker, folder):
    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    path = folder / "adapter.safetensors"
    if (config["format"] != "c_lora_qv_v1" or config["base_files_sha256"] != reranker.identity["files_sha256"]
            or config["adapter_sha256"] != sha256_file(path)
            or config["instruction"] != reranker.config["instruction"]):
        raise ValueError("Adapter identity mismatch")
    targets = install(reranker.model, config["rank"], config["alpha"])
    params, state = adapter_params(reranker.model), load_file(str(path))
    if targets != config["targets"] or params.keys() != state.keys():
        raise ValueError("Adapter targets mismatch")
    with torch.no_grad():
        for k, p in params.items():
            if p.shape != state[k].shape or not torch.isfinite(state[k]).all():
                raise ValueError("Invalid adapter tensor " + k)
            p.copy_(state[k])
    reranker.model.requires_grad_(False).eval()
    return reranker
