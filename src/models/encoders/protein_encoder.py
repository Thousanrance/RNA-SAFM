from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


class ProteinEncoder(nn.Module):
	"""Encodes protein token embeddings into a vector."""

	def __init__(
		self,
		input_dim: int = 1280,
		output_dim: int = 640,
		hidden_dim: int = 1024,
		num_layers: int = 1,
		num_heads: int = 8,
		ff_mult: int = 4,
		dropout: float = 0.1,
		mode: Literal["pro_cls_emb", "pro_emb"] = "pro_cls_emb",
		max_tokens: int = 1024,
		token_stride: int = 1,
		overlong_reduce_mode: Literal["adaptive_pool", "learnable_conv", "attention_pool"] = "adaptive_pool",
	) -> None:
		super().__init__()
		if mode not in {"pro_cls_emb", "pro_emb"}:
			raise ValueError("mode must be 'pro_cls_emb' or 'pro_emb'")
		if overlong_reduce_mode not in {"adaptive_pool", "learnable_conv", "attention_pool"}:
			raise ValueError("overlong_reduce_mode must be 'adaptive_pool', 'learnable_conv', or 'attention_pool'")
		self.mode = mode
		self.max_tokens = max_tokens
		self.token_stride = max(1, token_stride)
		self.overlong_reduce_mode = overlong_reduce_mode

		#################
		if self.mode == "pro_cls_emb": # 如果蛋白质是cls就用mlp，是全长token就用transformer
			layers: list[nn.Module] = []
			in_dim = input_dim
			for _ in range(max(1, num_layers)):
				layers.extend(
					[
						nn.Linear(in_dim, hidden_dim),
						nn.GELU(),
						nn.Dropout(dropout),
					]
				)
				in_dim = hidden_dim
			self.cls_backbone = nn.Sequential(*layers)
			self.out_proj = nn.Sequential(
				nn.LayerNorm(hidden_dim),
				nn.Linear(hidden_dim, output_dim),
			)
			return
		##################

		if hidden_dim % num_heads != 0:
			raise AssertionError("embed_dim must be divisible by num_heads")

		self.input_proj = nn.Linear(input_dim, hidden_dim)
		self.dropout = nn.Dropout(dropout)
		self.attention_reduce_proj = (
			nn.Sequential(
				nn.LayerNorm(input_dim),
				nn.Linear(input_dim, hidden_dim),
				nn.GELU(),
				nn.Linear(hidden_dim, 1),
			) if overlong_reduce_mode == "attention_pool" else None
		)
		self.token_downsample = (
			nn.Conv1d(
				in_channels=input_dim,
				out_channels=input_dim,
				kernel_size=self.token_stride,
				stride=self.token_stride,
				bias=False,
			)
			if self.overlong_reduce_mode == "learnable_conv" and self.token_stride > 1
			else None
		)

		encoder_layer = nn.TransformerEncoderLayer(
			d_model=hidden_dim,
			nhead=num_heads,
			dim_feedforward=hidden_dim * ff_mult,
			dropout=dropout,
			activation="gelu",
			batch_first=True,
			norm_first=True,
		)
		self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))

		self.pool_proj = nn.Sequential(
			nn.LayerNorm(hidden_dim),
			nn.Linear(hidden_dim, hidden_dim),
			nn.GELU(),
			nn.Linear(hidden_dim, 1),
		)
		self.out_proj = nn.Sequential(
			nn.LayerNorm(hidden_dim),
			nn.Linear(hidden_dim, output_dim),
		)

	def _sinusoidal_pos_emb(self, length: int, dim: int, device: torch.device) -> torch.Tensor:
		position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
		div_term = torch.exp(
			torch.arange(0, dim, 2, device=device, dtype=torch.float32)
			* (-math.log(10000.0) / max(dim, 1))
		)
		emb = torch.zeros(length, dim, device=device, dtype=torch.float32)
		emb[:, 0::2] = torch.sin(position * div_term)
		emb[:, 1::2] = torch.cos(position * div_term)
		return emb.unsqueeze(0)

	def forward(self, pro_emb: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
		"""Encode protein embeddings.

		Args:
			pro_emb: (B, Lp, Dp) or (B, 1, Dp) if mode is 'pro_cls_emb'
			mask: (B, Lp), True for valid tokens
		Returns:
			(B, output_dim)
		"""
		if self.mode == "pro_cls_emb":
			# Use the first token as CLS; expected shape is often (B, 1, D).
			cls = pro_emb[:, 0, :]
			h = self.cls_backbone(cls)
			return self.out_proj(h)

		x = pro_emb
		token_mask = mask

		# Downsample overlong token sequences before the transformer.
		if self.max_tokens > 0 and x.size(1) > self.max_tokens:
			if self.overlong_reduce_mode == "learnable_conv":
				x = self.token_downsample(x.transpose(1, 2)).transpose(1, 2)
				if token_mask is not None:
					token_mask = (
						F.max_pool1d(
							token_mask.to(dtype=x.dtype).unsqueeze(1),
							kernel_size=self.token_stride,
							stride=self.token_stride,
						)
						.squeeze(1)
						> 0
					)
				
				if x.size(1) > self.max_tokens:
					# If still too long after conv downsampling, apply adaptive pooling as a fallback.
					x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_tokens).transpose(1, 2)
					if token_mask is not None:
						token_mask = (
							F.adaptive_max_pool1d(
								token_mask.to(dtype=x.dtype).unsqueeze(1),
								self.max_tokens,
							)
							.squeeze(1)
							> 0
						)
			
			elif self.overlong_reduce_mode == "adaptive_pool":
				# Compress overlong token sequences to a fixed target length.
				x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_tokens).transpose(1, 2)
				if token_mask is not None:
					token_mask = (
						F.adaptive_max_pool1d(
							token_mask.to(dtype=x.dtype).unsqueeze(1),
							self.max_tokens,
						)
						.squeeze(1)
						> 0
					)
			elif self.overlong_reduce_mode == "attention_pool":
				# Select the most informative tokens by learned attention scores.
				reduce_logits = self.attention_reduce_proj(x).squeeze(-1)
				reduced_x = x.new_zeros((x.size(0), self.max_tokens, x.size(-1)))
				reduced_mask = None
				if token_mask is not None:
					reduced_mask = torch.zeros((x.size(0), self.max_tokens), device=x.device, dtype=torch.bool)
					reduce_logits = reduce_logits.masked_fill(~token_mask.bool(), float("-inf"))

				for batch_idx in range(x.size(0)):
					if token_mask is None:
						keep = self.max_tokens
					else:
						valid_count = int(token_mask[batch_idx].sum().item())
						keep = min(self.max_tokens, valid_count)
						if keep == 0:
							continue

					top_indices = torch.topk(reduce_logits[batch_idx], k=keep, dim=0).indices
					top_indices, _ = torch.sort(top_indices)
					reduced_x[batch_idx, :keep] = x[batch_idx, top_indices]
					if reduced_mask is not None:
						reduced_mask[batch_idx, :keep] = True

				x = reduced_x
				if reduced_mask is not None:
					token_mask = reduced_mask
			else:
				raise ValueError(f"Invalid overlong_reduce_mode: {self.overlong_reduce_mode}")

		h = self.input_proj(x)
		h = h + self._sinusoidal_pos_emb(h.size(1), h.size(2), h.device).to(h.dtype)
		h = self.dropout(h)

		padding_mask = None if token_mask is None else ~token_mask.bool()
		h = self.transformer(h, src_key_padding_mask=padding_mask)

		attn_logits = self.pool_proj(h).squeeze(-1)
		if token_mask is not None:
			attn_logits = attn_logits.masked_fill(~token_mask.bool(), float("-inf"))
		attn = torch.softmax(attn_logits, dim=1)
		pooled = torch.sum(h * attn.unsqueeze(-1), dim=1)
		return self.out_proj(pooled)
