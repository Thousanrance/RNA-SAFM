"""Lightning module for nucleotide micro-environment self-supervised pretraining.

The module combines five objectives:
1. Masked node modeling on RNA-side nodes.
2. Masked edge modeling while excluding protein-protein edges when role labels exist.
3. Noised position prediction.
4. Graph-level nucleotide/base-type prediction.
5. Graph-level binding-site prediction.

The backbone defaults to GINE, which is a strong and practical choice for
edge-aware molecular graphs. If you later want a stronger geometric bias, the
backbone class can be swapped for an equivariant encoder without changing the
training logic.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import nn
from torchmetrics import MeanMetric
from torch_geometric.data import Batch, Data
from torch_geometric.utils import negative_sampling

from src.models.components.gnn import NTGraphModule
from src.data.components.rna_vocab import RNA_TOKEN_TO_CLASS


def _first_attr(data: Data, names: Iterable[str]) -> Any:
	for name in names:
		if hasattr(data, name):
			value = getattr(data, name)
			if value is not None:
				return value
	return None


def _as_long_labels(value: Any) -> torch.Tensor | None:
	if value is None:
		return None
	tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
	tensor = tensor.long()
	return tensor.view(-1)


class NTGraphPretrainingLitModule(LightningModule):
	"""Self-supervised pretraining for nucleotide micro-environment graphs."""

	def __init__(
		self,
		encoder: nn.Module | None = None,
		hidden_dim: int = 256,
		num_node_types: int = 128,
		num_base_types: int = 5,
		num_edge_types: int = 3,
		node_mask_ratio: float = 0.15,
		edge_mask_ratio: float = 0.15,
		coord_noise_std: float = 0.1,
		mnm_weight: float = 1.0,
		mem_weight: float = 1.0,
		npp_weight: float = 1.0,
		base_weight: float = 1.0,
		binding_weight: float = 1.0,
		base_class_weight: list[float] | None = None,
		binding_pos_weight: float | None = None,
		optimizer: torch.optim.Optimizer | None = None,
		scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
		scheduler_frequency: int = 1,
		compile: bool = False,
	) -> None:
		super().__init__()
		self.save_hyperparameters(logger=False)

		self.encoder = encoder

		self.node_head = nn.Linear(hidden_dim, num_node_types)
		self.edge_head = nn.Linear(hidden_dim * 2, num_edge_types + 1)
		self.coord_head = nn.Sequential(
			nn.Linear(hidden_dim, hidden_dim),
			nn.SiLU(),
			nn.Linear(hidden_dim, 3),
		)
		self.base_head = nn.Linear(hidden_dim, num_base_types)
		self.binding_head = nn.Linear(hidden_dim, 1)

		self.train_loss = MeanMetric()
		self.val_loss = MeanMetric()
		self.test_loss = MeanMetric()

		self.train_mnm_loss = MeanMetric()
		self.val_mnm_loss = MeanMetric()
		self.test_mnm_loss = MeanMetric()

		self.train_mem_loss = MeanMetric()
		self.val_mem_loss = MeanMetric()
		self.test_mem_loss = MeanMetric()

		self.train_npp_loss = MeanMetric()
		self.val_npp_loss = MeanMetric()
		self.test_npp_loss = MeanMetric()

		self.train_base_loss = MeanMetric()
		self.val_base_loss = MeanMetric()
		self.test_base_loss = MeanMetric()

		self.train_base_acc = MeanMetric()
		self.val_base_acc = MeanMetric()
		self.test_base_acc = MeanMetric()

		self.train_binding_loss = MeanMetric()
		self.val_binding_loss = MeanMetric()
		self.test_binding_loss = MeanMetric()

		self.train_binding_acc = MeanMetric()
		self.val_binding_acc = MeanMetric()
		self.test_binding_acc = MeanMetric()

		if base_class_weight is not None:
			base_weight_tensor = torch.as_tensor(base_class_weight, dtype=torch.float)
			if int(base_weight_tensor.numel()) != int(num_base_types):
				raise ValueError(
					f"base_class_weight must have length {num_base_types}, got {base_weight_tensor.numel()}"
				)
			self.register_buffer("base_class_weight", base_weight_tensor)
		else:
			self.base_class_weight = None

		if binding_pos_weight is not None:
			self.register_buffer("binding_pos_weight", torch.as_tensor(float(binding_pos_weight), dtype=torch.float))
		else:
			self.binding_pos_weight = None

	@staticmethod
	def _ensure_batch(batch: Any) -> Batch:
		if isinstance(batch, Batch):
			return batch
		if isinstance(batch, Data):
			return Batch.from_data_list([batch])
		if isinstance(batch, list) and batch and all(isinstance(item, Data) for item in batch):
			return Batch.from_data_list(batch)
		raise TypeError(f"NTGraphPretrainingLitModule expects PyG Data/Batch, got {type(batch)}")

	@staticmethod
	def _clone_batch(batch: Batch) -> Batch:
		return batch.clone()

	def _node_input_mask(self, batch: Batch) -> torch.Tensor:
		# 根据data.entity构建RNA节点掩码
		entity = _first_attr(batch, ["entity"])
		if entity is None:
			raise ValueError("No node role information found in batch. Please provide an 'entity' field to identify RNA nodes for proper masking.")
		entity_tensor = torch.as_tensor(entity, device=batch.edge_index.device)
		rna_mask = entity_tensor == 1  # 0 is Protein, 1 is RNA
		return rna_mask

	def _protein_node_mask(self, batch: Batch) -> torch.Tensor | None:
		# 根据data.entity构建蛋白质节点掩码
		entity = _first_attr(batch, ["entity"])
		if entity is None:
			raise ValueError("No node role information found in batch. Please provide an 'entity' field to identify protein nodes for proper edge masking.")
		entity_tensor = torch.as_tensor(entity, device=batch.edge_index.device)
		protein_mask = entity_tensor == 0  # 0 is Protein, 1 is RNA
		return protein_mask

	def _node_labels(self, batch: Batch, device: torch.device | None = None) -> torch.Tensor | None:
		labels = batch.x
		tensor = _as_long_labels(labels)
		if tensor is None:
			return None
		return tensor.to(device=device) if device is not None else tensor

	def _edge_labels(self, batch: Batch, device: torch.device | None = None) -> torch.Tensor | None:
		labels = batch.edge_attr
		tensor = _as_long_labels(labels)
		if tensor is None:
			return None
		return tensor.to(device=device) if device is not None else tensor

	def _graph_labels(self, batch: Batch, names: list[str], device: torch.device | None = None) -> torch.Tensor | None:
		labels = _first_attr(batch, names)
		if labels is None:
			raise ValueError(f"None of the graph-level label fields {names} were found in the batch.")
		tensor = labels if isinstance(labels, torch.Tensor) else torch.as_tensor(labels)
		tensor = tensor.view(-1)
		return tensor.to(device=device) if device is not None else tensor

	def _log_metric(self, split: str, name: str, value: torch.Tensor, batch_size: int, prog_bar: bool = False) -> None:
		metric = getattr(self, f"{split}_{name}", None)
		if metric is None:
			return
		metric(value)
		self.log(
			f"{split}/{name}",
			metric,
			on_step=False,
			on_epoch=True,
			prog_bar=prog_bar,
			batch_size=batch_size,
		)
	
	def _base_type_labels(self, batch: Batch, device: torch.device | None = None) -> torch.Tensor | None:
		# 从batch中提取RNA碱基类型标签，存储在batch.base_type中，并将字符串转换为整数类别标签
		labels = batch.base_type
		labels_int = torch.tensor([RNA_TOKEN_TO_CLASS.get(str(token), 4) for token in labels], dtype=torch.long)
		return labels_int.to(device=device) if device is not None else labels_int

	def _binding_site_labels(self, batch: Batch, device: torch.device | None = None) -> torch.Tensor | None:
		labels = batch.is_binding_site
		tensor = labels if isinstance(labels, torch.Tensor) else torch.as_tensor(labels)
		tensor = tensor.view(-1)
		return tensor.to(device=device) if device is not None else tensor

	def _mask_node_features(self, batch: Batch, mask: torch.Tensor) -> Batch:
		corrupted = self._clone_batch(batch)
		if getattr(corrupted, "x", None) is not None:
			corrupted.x = corrupted.x.clone()
			if corrupted.x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.long):
				corrupted.x[mask] = 0
			else:
				corrupted.x[mask] = 0.0
		return corrupted

	def _mask_edges(self, batch: Batch, edge_mask: torch.Tensor) -> Batch:
		corrupted = self._clone_batch(batch)
		keep_mask = ~edge_mask
		corrupted.edge_index = corrupted.edge_index[:, keep_mask]
		if getattr(corrupted, "edge_attr", None) is not None:
			corrupted.edge_attr = corrupted.edge_attr[keep_mask]
		return corrupted

	def _mask_position(self, batch: Batch, mask: torch.Tensor) -> Batch:
		corrupted = self._clone_batch(batch)
		if getattr(corrupted, "pos", None) is not None:
			corrupted.pos = corrupted.pos.clone()
			noise = torch.randn_like(corrupted.pos) * float(self.hparams.coord_noise_std)
			corrupted.pos[mask] = corrupted.pos[mask] + noise[mask]
		return corrupted

	def _encode(self, batch: Batch) -> Dict[str, torch.Tensor]:
		return self.encoder(batch)

	def _masked_node_task(self, batch: Batch) -> tuple[torch.Tensor | None, Dict[str, torch.Tensor]]:
		labels = self._node_labels(batch, device=batch.edge_index.device)
		if labels is None:
			return None, {}

		candidate_mask = self._node_input_mask(batch)
		if candidate_mask.numel() == 0:
			return None, {}

		random_mask = torch.rand(candidate_mask.shape[0], device=batch.edge_index.device) < float(self.hparams.node_mask_ratio)
		mask = candidate_mask & random_mask
		if mask.sum() == 0:
			return None, {}

		corrupted = self._mask_node_features(batch, mask)
		encoded = self._encode(corrupted)
		logits = self.node_head(encoded["node_emb"])
		loss = F.cross_entropy(logits[mask], labels[mask])
		return loss, {"mnm_loss": loss.detach()}

	def _masked_edge_task(self, batch: Batch) -> tuple[torch.Tensor | None, Dict[str, torch.Tensor]]:
		if getattr(batch, "edge_index", None) is None or batch.edge_index.numel() == 0:
			return None, {}

		num_edges = int(batch.edge_index.shape[1])
		edge_random = torch.rand(num_edges, device=batch.edge_index.device) < float(self.hparams.edge_mask_ratio)

		protein_mask = self._protein_node_mask(batch)
		if protein_mask is not None:
			src, dst = batch.edge_index
			protein_protein = protein_mask[src] & protein_mask[dst]
			edge_random = edge_random & ~protein_protein

		if edge_random.sum() == 0:
			return None, {}

		corrupted = self._mask_edges(batch, edge_random)
		encoded = self._encode(corrupted)
		node_emb = encoded["node_emb"]

		pos_edge_index = batch.edge_index[:, edge_random]
		pos_edge_src, pos_edge_dst = pos_edge_index
		pos_feat = torch.cat([node_emb[pos_edge_src], node_emb[pos_edge_dst]], dim=-1)

		pos_labels = self._edge_labels(batch, device=batch.edge_index.device)
		if pos_labels is None:
			pos_target = torch.ones(pos_edge_src.shape[0], dtype=torch.long, device=batch.edge_index.device)
		else:
			pos_target = pos_labels[edge_random].long().clamp_min(0) + 1

		neg_edge_index = negative_sampling(
			edge_index=batch.edge_index,
			num_nodes=batch.num_nodes,
			num_neg_samples=int(pos_edge_src.shape[0]),
		)
		if neg_edge_index.numel() > 0:
			neg_src, neg_dst = neg_edge_index
			neg_feat = torch.cat([node_emb[neg_src], node_emb[neg_dst]], dim=-1)
			neg_target = torch.zeros(neg_src.shape[0], dtype=torch.long, device=batch.edge_index.device)
			feat = torch.cat([pos_feat, neg_feat], dim=0)
			target = torch.cat([pos_target, neg_target], dim=0)
		else:
			feat = pos_feat
			target = pos_target

		logits = self.edge_head(feat)
		loss = F.cross_entropy(logits, target)
		return loss, {"mem_loss": loss.detach()}

	def _noised_position_task(self, batch: Batch) -> tuple[torch.Tensor | None, Dict[str, torch.Tensor]]:
		if getattr(batch, "pos", None) is None:
			return None, {}

		candidate_mask = self._node_input_mask(batch)
		random_mask = torch.rand(candidate_mask.shape[0], device=batch.edge_index.device) < float(self.hparams.node_mask_ratio)
		mask = candidate_mask & random_mask
		if mask.sum() == 0:
			return None, {}

		corrupted = self._mask_position(batch, mask)
		encoded = self._encode(corrupted)
		pred_pos = self.coord_head(encoded["node_emb"])
		loss = F.mse_loss(pred_pos[mask], batch.pos[mask])
		return loss, {"npp_loss": loss.detach()}

	def _graph_level_tasks(self, batch: Batch) -> tuple[torch.Tensor | None, Dict[str, torch.Tensor]]:
		encoded = self._encode(batch)
		graph_emb = encoded["graph_emb"]

		losses: list[torch.Tensor] = []
		log_values: Dict[str, torch.Tensor] = {}

		base_labels = self._base_type_labels(batch, device=graph_emb.device)
		if base_labels is not None and base_labels.numel() == graph_emb.shape[0]:
			base_logits = self.base_head(graph_emb)
			base_loss = F.cross_entropy(base_logits, base_labels.long(), weight=self.base_class_weight)
			losses.append(float(self.hparams.base_weight) * base_loss)
			log_values["base_loss"] = base_loss.detach()
			base_pred = base_logits.argmax(dim=-1)
			log_values["base_acc"] = (base_pred == base_labels.long()).float().mean().detach()

		binding_labels = self._binding_site_labels(batch, device=graph_emb.device)
		if binding_labels is not None and binding_labels.numel() == graph_emb.shape[0]:
			binding_target = binding_labels.float().view(-1)
			binding_logits = self.binding_head(graph_emb).view(-1)
			binding_loss = F.binary_cross_entropy_with_logits(
				binding_logits,
				binding_target,
				pos_weight=self.binding_pos_weight,
			)
			losses.append(float(self.hparams.binding_weight) * binding_loss)
			log_values["binding_loss"] = binding_loss.detach()
			binding_pred = (torch.sigmoid(binding_logits) >= 0.5).float()
			log_values["binding_acc"] = (binding_pred == binding_target).float().mean().detach()

		if not losses:
			return None, {}

		total = sum(losses)
		return total, log_values

	def model_step(self, batch: Any) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		batch = self._ensure_batch(batch)

		losses: list[torch.Tensor] = []
		log_values: Dict[str, torch.Tensor] = {}

		node_loss, node_logs = self._masked_node_task(batch)
		if node_loss is not None:
			losses.append(float(self.hparams.mnm_weight) * node_loss)
			log_values.update(node_logs)

		edge_loss, edge_logs = self._masked_edge_task(batch)
		if edge_loss is not None:
			losses.append(float(self.hparams.mem_weight) * edge_loss)
			log_values.update(edge_logs)

		pos_loss, pos_logs = self._noised_position_task(batch)
		if pos_loss is not None:
			losses.append(float(self.hparams.npp_weight) * pos_loss)
			log_values.update(pos_logs)

		graph_loss, graph_logs = self._graph_level_tasks(batch)
		if graph_loss is not None:
			losses.append(graph_loss)
			log_values.update(graph_logs)

		if not losses:
			raise ValueError(
				"No self-supervised targets were found in the batch. "
				"Please provide node labels, edge labels, positions, and graph-level labels as available."
			)

		total_loss = sum(losses)
		log_values["loss"] = total_loss.detach()
		return total_loss, log_values

	def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
		batch = self._ensure_batch(batch)
		return self._encode(batch)

	def encode_graph(self, batch: Any) -> torch.Tensor:
		return self.forward(batch)["graph_emb"]

	def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
		loss, metrics = self.model_step(batch)
		batch_size = self._ensure_batch(batch).num_graphs
		self._log_metric("train", "loss", metrics["loss"], batch_size, prog_bar=True)
		for name in ("mnm_loss", "mem_loss", "npp_loss", "base_loss", "base_acc", "binding_loss", "binding_acc"):
			if name in metrics:
				self._log_metric("train", name, metrics[name], batch_size)
		return loss

	def validation_step(self, batch: Any, batch_idx: int) -> None:
		_, metrics = self.model_step(batch)
		batch_size = self._ensure_batch(batch).num_graphs
		self._log_metric("val", "loss", metrics["loss"], batch_size, prog_bar=True)
		for name in ("mnm_loss", "mem_loss", "npp_loss", "base_loss", "base_acc", "binding_loss", "binding_acc"):
			if name in metrics:
				self._log_metric("val", name, metrics[name], batch_size)

	def test_step(self, batch: Any, batch_idx: int) -> None:
		_, metrics = self.model_step(batch)
		batch_size = self._ensure_batch(batch).num_graphs
		self._log_metric("test", "loss", metrics["loss"], batch_size, prog_bar=True)
		for name in ("mnm_loss", "mem_loss", "npp_loss", "base_loss", "base_acc", "binding_loss", "binding_acc"):
			if name in metrics:
				self._log_metric("test", name, metrics[name], batch_size)

	def setup(self, stage: str) -> None:
		if self.hparams.compile and stage == "fit":
			self.encoder = torch.compile(self.encoder)

	def configure_optimizers(self) -> Dict[str, Any]:
		if callable(self.hparams.optimizer):
			optimizer = self.hparams.optimizer(params=self.parameters())
		else:
			optimizer = torch.optim.AdamW(
				self.parameters(),
				lr=1e-4,
				weight_decay=1e-4,
			)

		if callable(self.hparams.scheduler):
			scheduler = self.hparams.scheduler(optimizer=optimizer)
			return {
				"optimizer": optimizer,
				"lr_scheduler": {
					"scheduler": scheduler,
					"monitor": "val/loss",
					"interval": "epoch",
					"frequency": int(self.hparams.scheduler_frequency),
				},
			}

		return {"optimizer": optimizer}


NTGNNLitModule = NTGraphPretrainingLitModule