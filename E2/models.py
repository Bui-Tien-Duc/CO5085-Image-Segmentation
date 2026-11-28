"""E2 image classifiers. Custom attention uses only Linear and basic tensor ops.

References: https://docs.pytorch.org/docs/2.11/generated/torch.nn.MultiheadAttention.html
Scope: self-attention on fixed image tokens, no padding/causal masks, no CLS token.
"""
import math
import torch
from torch import nn

VARIANTS = ('custom_patch7', 'pytorch_patch7', 'custom_rows')


class CustomMSA(nn.Module):
    def __init__(self, embed_dim=64, heads=4, dropout=0.0):
        super().__init__()
        if embed_dim <= 0 or heads <= 0 or embed_dim % heads:
            raise ValueError('embed_dim must be positive and divisible by heads')
        self.embed_dim, self.heads = embed_dim, heads
        self.head_dim = embed_dim // heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, x, need_weights=False):
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError('Expected [batch, tokens, embed_dim]')
        b, n, _ = x.shape
        def split(projection):
            return projection(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        weighted = self.attention_dropout(weights) @ v
        joined = weighted.transpose(1, 2).contiguous().reshape(b, n, self.embed_dim)
        output = self.out_proj(joined)
        return (output, weights) if need_weights else output


def copy_custom_to_pytorch(custom, target):
    """PyTorch packs Q, K, V weights/biases in that order."""
    if target.embed_dim != custom.embed_dim or target.num_heads != custom.heads:
        raise ValueError('Attention dimensions differ')
    with torch.no_grad():
        target.in_proj_weight.copy_(torch.cat([
            custom.q_proj.weight, custom.k_proj.weight, custom.v_proj.weight], dim=0))
        target.in_proj_bias.copy_(torch.cat([
            custom.q_proj.bias, custom.k_proj.bias, custom.v_proj.bias], dim=0))
        target.out_proj.load_state_dict(custom.out_proj.state_dict())


class PyTorchMSA(nn.Module):
    def __init__(self, embed_dim=64, heads=4, dropout=0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, heads, dropout=dropout,
                                         bias=True, batch_first=True)

    def forward(self, x):
        output, _ = self.mha(x, x, x, need_weights=False)
        return output


class ImageTokenizer(nn.Module):
    def __init__(self, kind='patch7', embed_dim=64):
        super().__init__()
        if kind not in ('patch7', 'rows'):
            raise ValueError(kind)
        self.kind = kind
        self.token_count = 16 if kind == 'patch7' else 28
        self.projection = nn.Linear(49 if kind == 'patch7' else 28, embed_dim)

    def raw_tokens(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected Fashion-MNIST images [batch, 1, 28, 28]')
        if self.kind == 'rows':
            return x[:, 0, :, :]
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)
        return patches.permute(0, 2, 3, 1, 4, 5).contiguous().reshape(x.shape[0], 16, 49)

    def forward(self, x):
        return self.projection(self.raw_tokens(x))


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim=64, heads=4, ff_dim=128, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = CustomMSA(embed_dim, heads, dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ff_dim, embed_dim),
                                 nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.residual_dropout(self.attention(self.norm1(x)))
        return x + self.ffn(self.norm2(x))


class E2Classifier(nn.Module):
    def __init__(self, tokenizer='patch7', embed_dim=64, heads=4, blocks=2,
                 ff_dim=128, dropout=0.0, classes=10):
        super().__init__()
        self.tokenizer = ImageTokenizer(tokenizer, embed_dim)
        self.position = nn.Parameter(torch.empty(1, self.tokenizer.token_count, embed_dim))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList([EncoderBlock(embed_dim, heads, ff_dim, dropout)
                                    for _ in range(blocks)])
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, classes)

    def forward(self, images):
        x = self.tokenizer(images) + self.position
        for block in self.blocks:
            x = block(x)
        return self.classifier(self.norm(x).mean(dim=1))


def build_model(variant, embed_dim=64, heads=4, blocks=2, ff_dim=128, dropout=0.0):
    """With the same seed, patch variants start with identical corresponding weights.

    Construct canonical custom weights, then transfer them for the PyTorch variant.
    This copies weights, not attention outputs or a pretrained model.
    """
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    if blocks < 1:
        raise ValueError('blocks must be positive')
    model = E2Classifier('rows' if variant == 'custom_rows' else 'patch7',
                         embed_dim, heads, blocks, ff_dim, dropout)
    if variant == 'pytorch_patch7':
        for block in model.blocks:
            reference = PyTorchMSA(embed_dim, heads, dropout)
            copy_custom_to_pytorch(block.attention, reference.mha)
            block.attention = reference
    return model
