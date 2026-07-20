"""
Binding score prediction head for RNA language model fine-tuning.
The head takes RNA sequence embeddings and protein features to predict a binding score.
"""

from __future__ import annotations

import torch
from torch import nn

def _ensure_3d(x: torch.Tensor, field_name: str) -> torch.Tensor:
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected '{field_name}' to be 2D or 3D tensor, got shape {tuple(x.shape)}")

class BindingScorePredictor(nn.Module):
    def __init__(
        self,
        rna_input_dim: int = 640,
        protein_input_dim: int = 640,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.rna_proj = nn.Sequential(
            nn.Linear(rna_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.protein_proj = nn.Sequential(
            nn.Linear(protein_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # Output a single binding score
        )
    
    def forward(
        self,
        rna_emb: torch.Tensor,  # [B, L, rna_input_dim]
        protein_feats: torch.Tensor, # [B, output_dim=protein_input_dim=640]
        rna_emb_mask: torch.Tensor | None = None,  # [B, L]
    ) -> torch.Tensor:
        rna_emb = _ensure_3d(rna_emb, "rna_emb")
        if rna_emb_mask is not None:
            rna_pooled = rna_emb.masked_fill(rna_emb_mask.unsqueeze(-1) == 0, 0).mean(dim=1)  # [B, rna_input_dim]
        else:
            rna_pooled = rna_emb.mean(dim=1)  # [B, rna_input_dim]
        rna_feat = self.rna_proj(rna_pooled)  # [B, hidden_dim]

        if protein_feats is not None:
            protein_feat = self.protein_proj(protein_feats)  # [B, hidden_dim]
            fused_feat = torch.cat([rna_feat, protein_feat], dim=-1)  # [B, hidden_dim*2]
        else:
            fused_feat = torch.cat([rna_feat, torch.zeros_like(rna_feat)], dim=-1)  # [B, hidden_dim*2]

        binding_score = self.fusion(fused_feat).squeeze(-1)  # [B]
        return binding_score