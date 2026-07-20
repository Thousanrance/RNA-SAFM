from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from src.models.rnalm_module import RNALMModule

from src.utils import pylogger

log = pylogger.RankedLogger(__name__)

# Activation class
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor: 
        return torch.sigmoid(x) * x


class TimeEmbedding(nn.Module):
    def __init__(self, time_dim):
        super().__init__()
        self.time_dim = time_dim
        half_dim = time_dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        self.freqs = torch.exp(-embeddings * torch.arange(half_dim))
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            Swish(),
            nn.Linear(time_dim * 4, time_dim)
        )
        
    def forward(self, t):
        self.freqs = self.freqs.to(t.device)
        t_expanded = t.unsqueeze(-1) * self.freqs
        embeddings = torch.cat([torch.sin(t_expanded), torch.cos(t_expanded)], dim=-1)
        return self.mlp(embeddings)


class ConditionalBERTBlock(nn.Module):
    def __init__(self, BERT_block, hidden_dim, condition_dim):
        super().__init__()
        self.block = BERT_block
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, hidden_dim * 2)
        )

    def forward(self, x, condition_embedding, self_attn_padding_mask=None, need_head_weights=False):
        gamma, beta = self.modulation(condition_embedding).chunk(2, dim=-1)
        
        gamma = gamma.transpose(0, 1)
        beta = beta.transpose(0, 1)

        x = self.layer_norm(x) * (1 + gamma) + beta
        
        output = self.block(x, attention_mask=self_attn_padding_mask)
        return output


class RNALM(nn.Module):
    def __init__(
            self, 
            rnalm_name: str = "RNAFM",
            rnalm_ckpt_path: str | None = None,
            pro_feat_dim: int = 640,
            hidden_dim: int = 640,
            use_film: bool = False, # 是否使用 FiLM 条件化蛋白质嵌入
            condition_dropout_prob: float = 0.1,
            max_rna_len: int | None = None,
            condition: bool = True,
            flow_matching_type: str = 'discrete',
            adaptive: bool = False, 
        ):
        super().__init__()
        
        self.use_film = use_film

        if rnalm_name == "RNAFM":
            if rnalm_ckpt_path is None:
                log.info("No RNAFM checkpoint path provided. Using default pretrained weights.")
                # 消融实验：使用没有学习结构token的RNAFM权重
                from multimolecule import RnaFmForMaskedLM
                self.rna_lm = RnaFmForMaskedLM.from_pretrained("/data0/xiaozhenran/project/pretrain_modules/rnafm")
                from src.models.encoders.protein_encoder import ProteinEncoder
                self.protein_encoder = ProteinEncoder(
                    input_dim=1280,
                    output_dim=640,
                    hidden_dim=1024,
                    num_layers=1,
                    num_heads=8,
                    ff_mult=4,
                    dropout=0.1,
                    mode="pro_cls_emb",
                )
            else:
                rnalm_module = RNALMModule.load_from_checkpoint(rnalm_ckpt_path)
                self.rna_lm = rnalm_module.rna_lm
                self.protein_encoder = rnalm_module.protein_encoder
        else:
            raise ValueError(f"Unsupported RNA language model: {rnalm_name}")

        self.max_rna_len = max_rna_len
        self.adaptive = adaptive
        self.hidden_dim = hidden_dim
        self.condition_dropout_prob = condition_dropout_prob

        if self.use_film and not condition:
            raise ValueError("use_film requires condition=True")

        # Time embedding
        self.time_embedding = TimeEmbedding(hidden_dim)

        if condition:
            self.pro_mlp = nn.Sequential(
                nn.Linear(pro_feat_dim, pro_feat_dim),
                nn.SiLU(),
                nn.Linear(pro_feat_dim, hidden_dim)
            )

        if self.use_film:
            self.film = nn.Sequential(
                nn.Linear(1, pro_feat_dim),
                nn.SiLU(),
                nn.Linear(pro_feat_dim, pro_feat_dim * 2),
            )
        else:
            self.film = None

        if adaptive:
            self.condition_mlp = nn.Sequential(
                nn.Linear(hidden_dim*2, hidden_dim*2),
                nn.SiLU(),
                nn.Linear(hidden_dim*2, hidden_dim)
            )

            self.conditional_layers = nn.ModuleList([
                ConditionalBERTBlock(
                    BERT_block=layer,
                    hidden_dim=hidden_dim,
                    condition_dim=hidden_dim
                ) for layer in self.rna_lm.rnafm.encoder.layer
            ])
    
    def _encode_protein(self, pro_emb, pro_mask: Tensor | None = None) -> Tensor:
        if pro_mask is not None:
            pro_mask = pro_mask.bool()
        else:
            pro_mask = torch.zeros(pro_emb.size(0), pro_emb.size(1), dtype=torch.bool, device=pro_emb.device)
        protein_feats = self.protein_encoder(pro_emb, mask=~pro_mask)
        return protein_feats # [B, output_dim=pro_feat_dim=640]

    def _apply_film(self, pro_emb: Tensor, binding_score: Tensor | None) -> Tensor:
        if not self.use_film or self.film is None:
            return pro_emb
        if binding_score is None or (isinstance(binding_score, torch.Tensor) and binding_score.numel() == 0):
            raise ValueError("binding_score must be provided when use_film is True")

        binding_score = torch.as_tensor(binding_score, device=pro_emb.device, dtype=pro_emb.dtype).view(-1, 1)
        film_gamma, film_beta = self.film(binding_score).chunk(2, dim=-1)
        return pro_emb * (1.0 + film_gamma) + film_beta


    def rnalm_forward(self, x, repr_layers=[], padding_mask=None, need_head_weights=False, return_contacts=False):
        repr_layers = set(repr_layers)
        hidden_representations = {}
        if 0 in repr_layers:
            hidden_representations[0] = x

        if need_head_weights:
            attn_weights = []

        # (B, T, E) => (T, B, E)
        x = x.transpose(0, 1)

        # if not padding_mask.any():
        #     padding_mask = None

        for layer_idx, layer in enumerate(self.rna_lm.rnafm.encoder.layer):
            x = layer(
                x,
                attention_mask=padding_mask,
            )[0]
            if (layer_idx + 1) in repr_layers:
                hidden_representations[layer_idx + 1] = x.transpose(0, 1)
            
            """
            if need_head_weights:
                # (H, B, T, T) => (B, H, T, T)
                attn_weights.append(attn.transpose(1, 0))
            """
            

        x = self.rna_lm.rnafm.encoder.layer_norm(x)
        x = x.transpose(0, 1)  # (T, B, E) => (B, T, E)

        # last hidden representation should have layer norm applied
        if (layer_idx + 1) in repr_layers:
            hidden_representations[layer_idx + 1] = x

        lm_head_input = (x,) # lm_head need Tuple[Tensor, ...] as input
        x = self.rna_lm.lm_head(lm_head_input).logits

        result = {"logits": x, "representations": hidden_representations}
        return result
    

    def rnalm_adaptive_forward(self, x, t, pro_emb, repr_layers=[], padding_mask=None, need_head_weights=False, return_contacts=False):
        repr_layers = set(repr_layers)
        hidden_representations = {}
        if 0 in repr_layers:
            hidden_representations[0] = x

        if need_head_weights:
            attn_weights = []

        # (B, T, E) => (T, B, E)
        x = x.transpose(0, 1)

        # if not padding_mask.any():
        #     padding_mask = None
        
        if t is not None:
            condition_embedding = self.condition_mlp(torch.cat([t, pro_emb], dim=-1))
        else:
            condition_embedding = pro_emb

        for layer_idx, layer in enumerate(self.conditional_layers):
            x = layer(
                x,
                condition_embedding=condition_embedding,
                self_attn_padding_mask=padding_mask,
                need_head_weights=need_head_weights,
            )[0]
            if (layer_idx + 1) in repr_layers:
                hidden_representations[layer_idx + 1] = x.transpose(0, 1)

            """
            if need_head_weights:
                # (H, B, T, T) => (B, H, T, T)
                attn_weights.append(attn.transpose(1, 0))
            """

        x = self.rna_lm.rnafm.encoder.layer_norm(x)
        x = x.transpose(0, 1)  # (T, B, E) => (B, T, E)

        # last hidden representation should have layer norm applied
        if (layer_idx + 1) in repr_layers:
            hidden_representations[layer_idx + 1] = x

        lm_head_input = (x,) # lm_head need Tuple[Tensor, ...] as input
        x = self.rna_lm.lm_head(lm_head_input).logits

        result = {"logits": x, "representations": hidden_representations}

        return result

    def forward(self, x, t=None, guidance_scale=1.0, pro_emb=None, pro_mask=None, binding_score=None, padding_mask=None):
        
        seq_len = x.size(1)
        
        # Embed time
        if t is not None:
            t = self.time_embedding(t) # (B, 1) -> (B, hidden_dim)
            t = t.unsqueeze(1).expand(-1, seq_len, -1)  # Repeat time embedding for each token

        # Embed tokens
        x = self.rna_lm.get_input_embeddings()(x)

        if self.training and self.condition_dropout_prob > 0 and torch.rand(1).item() < self.condition_dropout_prob:
            pro_emb = None

        if self.use_film and (binding_score is None or (isinstance(binding_score, torch.Tensor) and binding_score.numel() == 0)):
            raise ValueError("binding_score must be provided when use_film is True")

        conditional_bool = False
        if pro_emb is not None:
            pro_emb = self._encode_protein(pro_emb, pro_mask=pro_mask) # [B, hidden_dim]
            if self.use_film:
                pro_emb = self._apply_film(pro_emb, binding_score)
            pro_emb = self.pro_mlp(pro_emb)
            pro_emb = pro_emb.unsqueeze(1).expand(-1, seq_len, -1)

            conditional_bool = True

            if self.adaptive:
                h_cond = x
                result_cond = self.rnalm_adaptive_forward(h_cond, t, pro_emb, repr_layers=[12])
                logits_cond = result_cond['logits']
            else:
                if t is not None:
                    h_cond = x + t + pro_emb
                else:
                    h_cond = x + pro_emb
                result_cond = self.rnalm_forward(h_cond, repr_layers=[12])
                logits_cond = result_cond['logits']


        if self.adaptive:
            h_uncond = x
            zero_pro_emb = torch.zeros_like(pro_emb) if pro_emb is not None else x.new_zeros(x.size(0), seq_len, x.size(-1))
            result_uncond = self.rnalm_adaptive_forward(h_uncond, t, zero_pro_emb, repr_layers=[12])
            logits_uncond = result_uncond['logits']
        else:
            if t is not None:
                h_uncond = x + t
            else:
                h_uncond = x
            result_uncond = self.rnalm_forward(h_uncond, repr_layers=[12])
            logits_uncond = result_uncond['logits']


        if conditional_bool:
            logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
        else:
            logits = logits_uncond

        return logits