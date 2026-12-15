#!/usr/bin/env python3
"""Pure PyTorch causal Transformer for EXP-01, instantiated from config only.

Architecture: 6 layers, d_model=256, 4 heads, d_ff=1024, max_seq_len=128,
Pre-LayerNorm, GELU, learned positional embeddings, tied token/output
embeddings (lm_head.weight == token_emb.weight) plus lm_head bias.
Strict FP32; no external weight/checkpoint loaders are used anywhere.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CONFIG = {
    "vocab_size": 19,
    "n_layers": 6,
    "d_model": 256,
    "n_heads": 4,
    "d_ff": 1024,
    "max_seq_len": 128,
    "tie_word_embeddings": True,
}

INIT_SCHEMES = [
    "zeros",
    "normal_1.0",
    "normal_1e-4",
    "calibrated_0.02_res_scale",
]


def init_description(scheme: str) -> str:
    if scheme == "zeros":
        return "All Linear/Embedding/LayerNorm weights and biases = 0.0"
    if scheme == "normal_1.0":
        return "Normal(0, std=1.0) for Linear/Embedding weights; biases 0; LayerNorm 1/0"
    if scheme == "normal_1e-4":
        return "Normal(0, std=1e-4) for Linear/Embedding weights; biases 0; LayerNorm 1/0"
    if scheme == "calibrated_0.02_res_scale":
        return (
            "Normal(0, std=0.02) + residual scale 1/sqrt(2*6)=1/sqrt(12) "
            "on attn.out_proj and ffn.proj_out; biases 0; LayerNorm 1/0"
        )
    raise ValueError(f"Unknown init scheme: {scheme}")


def causal_mask(seq_len: int, device):
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x, mask):
        b, t, c = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(mask[None, None, :t, :t], torch.finfo(att.dtype).min)
        att = F.softmax(att, dim=-1)
        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.out_proj(y)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(d_ff, d_model, bias=True)

    def forward(self, x):
        return self.proj_out(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = MLP(d_model, d_ff)

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ffn(self.ln2(x))
        return x


class CausalTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_layers: int = 6,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 128,
        tie_word_embeddings: bool = True,
    ):
        super().__init__()
        self.config = {
            "vocab_size": int(vocab_size),
            "n_layers": int(n_layers),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "d_ff": int(d_ff),
            "max_seq_len": int(max_seq_len),
            "tie_word_embeddings": bool(tie_word_embeddings),
        }
        self.max_seq_len = int(max_seq_len)
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)
        if tie_word_embeddings:
            self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids, return_activations: bool = False):
        b, t = input_ids.shape
        if t > self.max_seq_len:
            raise ValueError(
                f"Sequence length {t} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        mask = causal_mask(t, input_ids.device)
        activations = [] if return_activations else None
        for block in self.blocks:
            x = block(x, mask)
            if return_activations:
                activations.append(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if return_activations:
            return logits, activations
        return logits


def _zero_module_params(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.zeros_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.zeros_(module.weight)
    elif isinstance(module, nn.LayerNorm):
        nn.init.zeros_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_zeros(model: nn.Module):
    """Zero every Linear/Embedding/LayerNorm weight and bias in place."""
    for module in model.modules():
        _zero_module_params(module)
    return {"scheme": "zeros", "description": init_description("zeros")}


def init_normal(model: nn.Module, std: float):
    """Initialize Linear/Embedding weights ~ N(0, std^2); biases 0; LN 1/0."""
    seen_weight_ids = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            wid = id(module.weight)
            if wid not in seen_weight_ids:
                seen_weight_ids.add(wid)
                nn.init.normal_(module.weight, mean=0.0, std=float(std))
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return {"scheme": f"normal_{std}"}


def init_calibrated(model: nn.Module, std: float = 0.02):
    """GPT-2 style init with residual scaling on block output projections."""
    init_normal(model, std)
    n_layers = len(model.blocks)
    res_scale = 1.0 / math.sqrt(2.0 * n_layers)
    scaled = []
    for block in model.blocks:
        block.attn.out_proj.weight.data.mul_(res_scale)
        block.ffn.proj_out.weight.data.mul_(res_scale)
        scaled.append(res_scale)
    return {
        "scheme": "calibrated_0.02_res_scale",
        "std": std,
        "res_scale": res_scale,
        "n_layers": n_layers,
    }


def init_model(model: nn.Module, scheme: str):
    if scheme == "zeros":
        return init_zeros(model)
    if scheme == "normal_1.0":
        return init_normal(model, 1.0)
    if scheme == "normal_1e-4":
        return init_normal(model, 1e-4)
    if scheme == "calibrated_0.02_res_scale":
        return init_calibrated(model, 0.02)
    raise ValueError(f"Unknown init scheme: {scheme}")


def build_model(config: dict, init_scheme: str, seed: int = 42, device: str = "cpu"):
    """Construct a model from config only and apply the explicit init scheme.

    RNG is explicitly re-seeded before both construction and sacrificial init so
    the resulting initial weights are identical across processes/devices.
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = CausalTransformer(
        vocab_size=cfg["vocab_size"],
        n_layers=cfg["n_layers"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        tie_word_embeddings=cfg.get("tie_word_embeddings", True),
    )
    # Re-seed immediately before the explicit init so draws do not depend on
    # whatever default constructor initialization consumed.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    info = init_model(model, init_scheme)
    model._init_info = info
    model.to(device)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def l2_grad_norm(module: nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().double().pow(2).sum().item()
    return math.sqrt(total)
