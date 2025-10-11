import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple

class MultiHeadAttention(nn.Module):
    """Self-contained multi-head attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False) 
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)

        # Linear transformations
        Q = self.w_q(query).view(batch_size, seq_len_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)

        # Attention computation
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Clip scores to prevent overflow
        scores = torch.clamp(scores, min=-50, max=50)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.d_model)
        output = self.w_o(output)

        return output

class TransformerBlock(nn.Module):
    """Self-contained transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)  
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, self_mask=None, cross_mask=None):
        # Self attention
        attn_out = self.self_attn(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Cross attention if context provided
        if context is not None:
            cross_out = self.cross_attn(x, context, context, cross_mask)
            x = self.norm2(x + self.dropout(cross_out))

        # Feed forward
        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout(ff_out))

        return x

class DualPoseTransformer(nn.Module):

    def __init__(self, config: dict):
        super().__init__()

        self.d_model = config['d_model']
        self.label_strategy = config['label_strategy']

        # Input projection
        self.input_projection = nn.Linear(config['input_dim'], config['d_model'])

        # Positional encoding
        self.register_buffer('pos_encoding', self._create_pos_encoding(config['d_model'], config['max_seq_len']))

        # Transformer blocks
        self.mouse1_blocks = nn.ModuleList([
            TransformerBlock(config['d_model'], config['n_heads'], config['d_ff'], config['dropout'])
            for _ in range(config['n_layers'])
        ])

        self.mouse2_blocks = nn.ModuleList([
            TransformerBlock(config['d_model'], config['n_heads'], config['d_ff'], config['dropout'])
            for _ in range(config['n_layers'])
        ])

        self.dropout = nn.Dropout(config['dropout'])

        # Classification heads
        if config['label_strategy'] == 'dual_output':
            self.mouse1_classifier = self._make_classifier(config['d_model'], config['num_classes'], config['dropout'])
            self.mouse2_classifier = self._make_classifier(config['d_model'], config['num_classes'], config['dropout'])
        elif config['label_strategy'] == 'joint_labels':
            joint_classes = config['num_classes'] * config['num_classes']
            self.joint_classifier = self._make_classifier(config['d_model'] * 2, joint_classes, config['dropout'])
        else:  # 'mouse1_only'
            self.single_classifier = self._make_classifier(config['d_model'] * 2, config['num_classes'], config['dropout'])

        # Initialize weights
        self.apply(self._init_weights)

    def _create_pos_encoding(self, d_model: int, max_len: int):
        """Create positional encoding."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

    def _make_classifier(self, input_dim: int, output_dim: int, dropout: float):
        """Create a classification head."""
        return nn.Sequential(
            nn.LayerNorm(input_dim, eps=1e-6),
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, output_dim)
        )

    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, mouse_seqs):
        """Forward pass. Accepts a list of mouse sequences, uses first two for dual output."""
        mouse1_seq = mouse_seqs[0]
        mouse2_seq = mouse_seqs[1]
        batch_size, seq_len, _ = mouse1_seq.shape

        # Project to model dimension
        mouse1_emb = self.input_projection(mouse1_seq)
        mouse2_emb = self.input_projection(mouse2_seq)

        # Add positional encoding
        mouse1_emb = mouse1_emb + self.pos_encoding[:, :seq_len, :]
        mouse2_emb = mouse2_emb + self.pos_encoding[:, :seq_len, :]

        # Apply dropout
        mouse1_emb = self.dropout(mouse1_emb)
        mouse2_emb = self.dropout(mouse2_emb)

        # Transformer layers with alternating self and cross attention
        mouse1_repr = mouse1_emb
        mouse2_repr = mouse2_emb

        for i in range(len(self.mouse1_blocks)):
            # Self attention
            mouse1_repr = self.mouse1_blocks[i](mouse1_repr, context=None)
            mouse2_repr = self.mouse2_blocks[i](mouse2_repr, context=None)

            # Cross attention
            mouse1_repr = self.mouse1_blocks[i](mouse1_repr, context=mouse2_repr)
            mouse2_repr = self.mouse2_blocks[i](mouse2_repr, context=mouse1_repr)

        # Extract final representations (last token)
        mouse1_final = mouse1_repr[:, -1, :]  # (batch_size, d_model)
        mouse2_final = mouse2_repr[:, -1, :]  # (batch_size, d_model)

        # Classification
        if self.label_strategy == 'dual_output':
            mouse1_logits = self.mouse1_classifier(mouse1_final)
            mouse2_logits = self.mouse2_classifier(mouse2_final)
            return mouse1_logits, mouse2_logits
        elif self.label_strategy == 'joint_labels':
            combined = torch.cat([mouse1_final, mouse2_final], dim=1)
            joint_logits = self.joint_classifier(combined)
            return joint_logits
        else:  # 'mouse1_only'
            combined = torch.cat([mouse1_final, mouse2_final], dim=1)
            logits = self.single_classifier(combined)
            return logits
