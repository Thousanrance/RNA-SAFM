"""Structure-token prediction head for RNA language model fine-tuning.

The head fuses token-level RNA embeddings with pooled protein conditions and
optionally modulates the protein context with a binding score via FiLM.
"""

from __future__ import annotations

import torch
from torch import nn


def _ensure_3d(x: torch.Tensor, field_name: str) -> torch.Tensor:
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected '{field_name}' to be 2D or 3D tensor, got shape {tuple(x.shape)}")


def _to_batch_vector(x: torch.Tensor, field_name: str) -> torch.Tensor:
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        return x.mean(dim=1)
    raise ValueError(f"Expected '{field_name}' to be 2D or 3D tensor, got shape {tuple(x.shape)}")


class StructTokenPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int = 640,
        hidden_dim: int = 512,
        num_struct_tokens: int = 64,
        use_film: bool = False,
        protein_input_dim: int = 640, 
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_struct_tokens = num_struct_tokens
        self.use_film = use_film

        self.rna_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        
        self.protein_proj = nn.Sequential(
            nn.Linear(protein_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_struct_tokens)

        if use_film:
            self.film = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim * 2),
            )
        else:
            self.film = None

    def forward(
        self,
        rna_emb: torch.Tensor,
        protein_feats: torch.Tensor | None, # [B, output_dim=protein_input_dim=640]
        binding_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rna_emb = _ensure_3d(rna_emb, "rna_emb")
        rna_state = self.rna_proj(rna_emb)
        device = rna_state.device

        if protein_feats is None:
            protein_context = torch.zeros(rna_state.shape[0], self.hidden_dim, device=device, dtype=rna_state.dtype)
        else:
            protein_feats = _to_batch_vector(protein_feats.to(device=device, dtype=rna_state.dtype), "protein_feats")
            protein_context = self.protein_proj(protein_feats)

        if self.use_film and self.film is not None:
            if binding_score is None:
                binding_score = torch.zeros(rna_state.shape[0], 1, device=device, dtype=rna_state.dtype)
            else:
                binding_score = binding_score.to(device=device, dtype=rna_state.dtype).view(-1, 1)
            film_gamma, film_beta = self.film(binding_score).chunk(2, dim=-1)
            protein_context = protein_context * (1.0 + film_gamma) + film_beta

        context = protein_context.unsqueeze(1).expand(-1, rna_state.shape[1], -1)
        fused = self.fusion(torch.cat([rna_state, context], dim=-1))
        return self.classifier(fused)
        