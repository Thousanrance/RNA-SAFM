from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, SequentialSampler
from src.utils import pylogger

log = pylogger.RankedLogger(__name__)


def _to_tensor(x: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
	if isinstance(x, torch.Tensor):
		return x if dtype is None else x.to(dtype=dtype)
	t = torch.as_tensor(x)
	return t if dtype is None else t.to(dtype=dtype)


def _ensure_seq2d(x: torch.Tensor, field_name: str) -> torch.Tensor:
	"""Ensure embedding tensor is 2D as [seq_len, hidden_dim].

	Compatibility:
	- [hidden_dim] -> [1, hidden_dim]
	- [seq_len, hidden_dim] -> unchanged
	"""
	if x.ndim == 1:
		return x.unsqueeze(0)
	if x.ndim == 2:
		return x
	raise ValueError(
		f"Expected '{field_name}' to be 1D or 2D tensor, got shape {tuple(x.shape)}"
	)


class DictDataset(Dataset):
	"""Simple map-style dataset backed by a list of dict records."""

	def __init__(self, records: list[Dict[str, Any]]) -> None:
		self.records = records

	def __len__(self) -> int:
		return len(self.records)

	def __getitem__(self, idx: int) -> Dict[str, Any]:
		return self.records[idx]


class LengthAwareBatchSampler(Sampler[list[int]]):
	"""Batch sampler that keeps similar sequence lengths in one batch.

	When shuffle=True, it first shuffles all indices, then sorts by length inside
	each local bucket, and finally shuffles batch order. This reduces padding while
	still keeping stochasticity across epochs.
	"""

	def __init__(
		self,
		sampler: Sampler[int],
		batch_size: int,
		lengths: list[int] | None = None,
		shuffle: bool = True,
		drop_last: bool = False,
		bucket_size_multiplier: int = 50,
		seed: int = 0,
	) -> None:
		if batch_size <= 0:
			raise ValueError(f"batch_size must be positive, got {batch_size}")
		if bucket_size_multiplier <= 0:
			raise ValueError(
				f"bucket_size_multiplier must be positive, got {bucket_size_multiplier}"
			)
		if sampler is None:
			raise ValueError("sampler must not be None")
		if lengths is None:
			lengths = self._infer_lengths_from_sampler(sampler)

		self.sampler = sampler
		self.lengths = lengths
		self.batch_size = batch_size
		self.shuffle = shuffle
		self.drop_last = drop_last
		self.bucket_size = batch_size * bucket_size_multiplier
		self.seed = seed
		self.epoch = 0

	@staticmethod
	def _infer_lengths_from_sampler(sampler: Sampler[int]) -> list[int]:
		"""Infer RNA lengths from sampler's underlying dataset for Lightning rebuilds."""
		dataset = getattr(sampler, "data_source", None)
		if dataset is None:
			dataset = getattr(sampler, "dataset", None)
		if dataset is None or not hasattr(dataset, "records"):
			raise ValueError(
				"lengths is required when sampler has no accessible dataset records"
			)

		lengths: list[int] = []
		for rec in dataset.records:
			rna_seq = rec.get("rna_seq")
			if rna_seq is not None:
				lengths.append(len(str(rna_seq)))
				continue
			rna_struct_token_labels = rec.get("rna_struct_token_labels")
			if rna_struct_token_labels is not None:
				lengths.append(len(rna_struct_token_labels))
				continue
			raise KeyError(
				"Cannot infer RNA length: missing 'rna_seq' and 'rna_struct_token_labels'"
			)
		return lengths

	def set_epoch(self, epoch: int) -> None:
		self.epoch = int(epoch)

	def __iter__(self) -> Iterator[list[int]]:
		if len(self.lengths) == 0:
			return

		g = torch.Generator()
		g.manual_seed(self.seed + self.epoch)

		indices = list(self.sampler)
		if not indices:
			return

		if self.shuffle:
			perm = torch.randperm(len(indices), generator=g, dtype=torch.long).tolist()
			indices = [indices[i] for i in perm]

		if self.shuffle:
			sorted_indices: list[int] = []
			for start in range(0, len(indices), self.bucket_size):
				bucket = indices[start : start + self.bucket_size]
				bucket.sort(key=lambda i: self.lengths[i])
				sorted_indices.extend(bucket)
		else:
			sorted_indices = indices
			sorted_indices.sort(key=lambda i: self.lengths[i])

		batches: list[list[int]] = []
		for start in range(0, len(sorted_indices), self.batch_size):
			batch = sorted_indices[start : start + self.batch_size]
			if len(batch) < self.batch_size and self.drop_last:
				continue
			batches.append(batch)

		if self.shuffle and batches:
			order = torch.randperm(len(batches), generator=g, dtype=torch.long).tolist()
			for i in order:
				yield batches[i]
			return

		for batch in batches:
			yield batch

	def __len__(self) -> int:
		n = len(self.sampler)
		if self.drop_last:
			return n // self.batch_size
		return (n + self.batch_size - 1) // self.batch_size


@dataclass
class BatchPadConfig:
	pad_value: float = 0.0


class RBPDataModule(LightningDataModule):
	"""DataModule for protein-RNA binding tasks used by VAE and LDM.

	Expected input file is a torch-serialized dict. Supported formats:
	{"train": [record...], "val": [record...], "test": [record...]}
	where each record is a dict containing
	{
		"index": int,  # optional, for tracking original record index
		"PDB": str,  # optional, for tracking original PDB ID
		"protein_chain_id": str,  # optional, for tracking original protein chain ID
		"rna_chain_id": str,  # optional, for tracking original RNA chain ID
		"protein_seq": str,
		"Uniprot ID": str,  # optional, for tracking original Uniprot ID
		"rna_seq": str,
		"rna_emb": Tensor of shape (L, D) # optional
		"pro_cls_emb": Tensor of shape (P_emb_dim,),  # optional, but if no pro_emb is provided, pro_cls_emb should be provided.
		"pro_emb": Tensor of shape (P_seq_len, P_emb_dim),  # optional, but if no pro_cls_emb is provided, pro_emb should be provided.
		"rna_secondary_structure": str,  # optional, e.g. "(((...)))"
		"rna_binding_sites": list of int,  # optional, same length as rna_seq, 1 for binding site, 0 for non-binding site.
		"belong_to": str,  # optional, for tracking which cif file the record belongs to, e.g. "PDBID_chainID_RNAchainID"
		"rna_struct_tokens": list of PyG Data,  # no need to be included in metadata.
		"rna_struct_token_labels": list of int,  # optional, same length as rna_seq.
		"binding_score": float,  # optional
	}
	"""

	def __init__(
		self,
		data_path: str,
		batch_size: int = 32,
		num_workers: int = 0,
		pin_memory: bool = False,
		pad_value: float = 0.0,
		struct_token_pad_value: int = -1,
		max_rna_len: int | None = None,
		strip_N_in_rna: bool = False,
		binding_score_key: str | None = None,
		protein_emb_key: str = "pro_cls_emb",
		shuffle: bool = True,
		bucket_by_rna_length: bool = False,
		bucket_size_multiplier: int = 50,
		drop_last: bool = False,
		sampler_seed: int = 42,
	) -> None:
		super().__init__()
		self.save_hyperparameters(logger=False)

		self.data_train: Optional[Dataset] = None
		self.data_val: Optional[Dataset] = None
		self.data_test: Optional[Dataset] = None
		self._train_batch_sampler: Optional[LengthAwareBatchSampler] = None

		self.batch_size_per_device = batch_size
		self.pad_cfg = BatchPadConfig(pad_value=pad_value)
		self.struct_token_pad_cfg = BatchPadConfig(pad_value=struct_token_pad_value)

		self.max_rna_len = max_rna_len
		self.strip_N_in_rna = strip_N_in_rna
		self.binding_score_key = binding_score_key
		self.protein_emb_key = protein_emb_key
		self.shuffle = shuffle
		self.bucket_by_rna_length = bucket_by_rna_length
		self.bucket_size_multiplier = bucket_size_multiplier
		self.drop_last = drop_last
		self.sampler_seed = sampler_seed

	def prepare_data(self) -> None:
		# Data is expected to exist locally.
		pass

	@staticmethod
	def _records_from_dict_of_lists(split_data: Dict[str, Any]) -> list[Dict[str, Any]]:
		keys = list(split_data.keys())
		if not keys:
			return []
		length = len(split_data[keys[0]])
		records = []
		for i in range(length):
			rec = {k: split_data[k][i] for k in keys}
			records.append(rec)
		return records

	@staticmethod
	def _normalize_split(split_data: Any) -> list[Dict[str, Any]]:
		if isinstance(split_data, list):
			return split_data
		if isinstance(split_data, dict):
			return RBPDataModule._records_from_dict_of_lists(split_data)
		raise TypeError(f"Unsupported split data type: {type(split_data)}")

	@staticmethod
	def _extract_prefixed_split(raw: Dict[str, Any], prefix: str) -> list[Dict[str, Any]]:
		split_dict = {}
		p = f"{prefix}_"
		for k, v in raw.items():
			if k.startswith(p):
				split_dict[k[len(p) :]] = v
		if not split_dict:
			return []
		return RBPDataModule._records_from_dict_of_lists(split_dict)

	@staticmethod
	def _require_key(d: Dict[str, Any], key: str) -> Any:
		if key not in d:
			raise KeyError(f"Required key '{key}' not found in record")
		return d[key]

	@staticmethod
	def _resolve_protein_id(record: Dict[str, Any]) -> str:
		for key in ("protein_id", "Uniprot ID", "PDB"):
			value = record.get(key)
			if value not in (None, ""):
				return str(value)
		pdb = record.get("PDB")
		protein_chain_id = record.get("protein_chain_id")
		if pdb not in (None, "") and protein_chain_id not in (None, ""):
			return f"{pdb}_{protein_chain_id}"
		return "unknown_protein"

	@staticmethod
	def _resolve_rna_id(record: Dict[str, Any]) -> str:
		for key in ("rna_id", "belong_to", "PDB"):
			value = record.get(key)
			if value not in (None, ""):
				return str(value)
		pdb = record.get("PDB")
		rna_chain_id = record.get("rna_chain_id")
		if pdb not in (None, "") and rna_chain_id not in (None, ""):
			protein_chain_id = record.get("protein_chain_id")
			if protein_chain_id not in (None, ""):
				return f"{pdb}_{protein_chain_id}_{rna_chain_id}"
			return f"{pdb}_{rna_chain_id}"
		return "unknown_rna"

	@staticmethod
	def _resolve_rna_len(record: Dict[str, Any]) -> int:
		"""Resolve RNA length from available fields for bucketing."""
		rna_seq = record.get("rna_seq")
		if rna_seq is not None:
			return len(str(rna_seq))

		rna_struct_token_labels = record.get("rna_struct_token_labels")
		if rna_struct_token_labels is not None:
			return len(rna_struct_token_labels)

		raise KeyError(
			"Cannot resolve RNA length for bucketing: missing 'rna_seq' and 'rna_struct_token_labels'"
		)

	def _pad_1d_batch(
		self, values: list[torch.Tensor], pad_value: int | float = 0.0, max_len: int | None = None
	) -> tuple[torch.Tensor, torch.Tensor]:
		if max_len is None:
			max_len = max(int(v.shape[0]) for v in values)
		# 如果pad_value是整数，则使用整数类型的输出，否则使用float类型的输出。
		if isinstance(pad_value, int):
			out = torch.full((len(values), max_len), pad_value, dtype=torch.long)
		else:
			out = torch.full((len(values), max_len), float(pad_value), dtype=torch.float32)
		mask = torch.zeros((len(values), max_len), dtype=torch.bool)
		for i, value in enumerate(values):
			length = min(int(value.shape[0]), max_len)
			out[i, :length] = value[:length]
			mask[i, :length] = True
		return out, mask

	def setup(self, stage: Optional[str] = None) -> None:
		if self.trainer is not None:
			if self.hparams.batch_size % self.trainer.world_size != 0:
				raise RuntimeError(
					f"Batch size ({self.hparams.batch_size}) is not divisible by world size ({self.trainer.world_size})."
				)
			self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

		if self.data_train is not None and self.data_val is not None and self.data_test is not None:
			return

		# Dataset .pt contains python objects, so it must be loaded with weights_only=False.
		raw = torch.load(self.hparams.data_path, mmap=True, weights_only=False)
		if not isinstance(raw, dict):
			raise TypeError("Loaded data must be a dict")

		if {"train", "val", "test"}.issubset(raw.keys()):
			train_records = self._normalize_split(raw["train"])
			val_records = self._normalize_split(raw["val"])
			test_records = self._normalize_split(raw["test"])
		elif {"train", "val"}.issubset(raw.keys()):
			train_records = self._normalize_split(raw["train"])
			val_records = self._normalize_split(raw["val"])
			test_records = self._normalize_split(raw["val"])
			log.warning("Found train/val splits but no test split. Reusing val split as test split.")
		elif {"train", "test"}.issubset(raw.keys()):
			train_records = self._normalize_split(raw["train"])
			val_records = self._normalize_split(raw["test"])
			test_records = self._normalize_split(raw["test"])
			log.warning("Found 'train' and 'test' splits but no 'val' split. Using 'test' split for validation as well.")
		elif any(key.startswith("train_") for key in raw.keys()):
			train_records = self._extract_prefixed_split(raw, "train")
			val_records = self._extract_prefixed_split(raw, "val")
			test_records = self._extract_prefixed_split(raw, "test")
			if not train_records:
				raise KeyError("Could not extract train split from prefixed data file")
			if not val_records:
				log.warning("Found prefixed train split but no val split; using train split for validation as well.")
				val_records = train_records
			if not test_records:
				log.warning("Found prefixed train split but no test split; using train split for test as well.")
				test_records = train_records
		else:
			raise KeyError("Could not find train/val/test splits in data file")

		self.data_train = DictDataset(train_records)
		self.data_val = DictDataset(val_records)
		self.data_test = DictDataset(test_records)

		if self.max_rna_len is None:
			log.info("max_rna_len is None; using per-batch dynamic RNA lengths in collate")

	def _pad_seq_batch(
		self, seqs: list[torch.Tensor], pad_value: float = 0.0, max_len: int | None = None
	) -> tuple[torch.Tensor, torch.Tensor]:
		if max_len is None:
			max_len = max(int(s.shape[0]) for s in seqs)
		feat_dim = int(seqs[0].shape[-1])
		out = torch.full((len(seqs), max_len, feat_dim), pad_value, dtype=seqs[0].dtype)
		mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
		for i, s in enumerate(seqs):
			l = min(int(s.shape[0]), max_len)
			out[i, :l] = s[:l]
			mask[i, :l] = True
		return out, mask

	def _collate(self, batch: list[Dict[str, Any]]) -> Dict[str, Any]:
		out: Dict[str, Any] = {}

		if not self.shuffle: # 如果batch间没有打乱，则batch内打乱
			batch = [batch[i] for i in torch.randperm(len(batch))]

		# Sequence embeddings
		pro_tensors = [
			_ensure_seq2d(
				_to_tensor(self._require_key(b, self.protein_emb_key), dtype=torch.float32),
				self.protein_emb_key,
			)
			for b in batch
		]
		pro_emb, pro_mask = self._pad_seq_batch(pro_tensors, self.pad_cfg.pad_value)
		out["pro_emb"] = pro_emb
		out["pro_mask"] = pro_mask

		out["rna_seq"] = [str(self._require_key(b, "rna_seq")) for b in batch]
		if self.strip_N_in_rna:
			# 去掉rna序列头尾的N（中间的N保留）
			out["rna_seq"] = [seq.strip("N") for seq in out["rna_seq"]]
		out["rna_secondary_structure"] = [str(b.get("rna_secondary_structure", "")) for b in batch]

		if self.max_rna_len is None:
			max_rna_len = max(len(seq) for seq in out["rna_seq"])
		else:
			max_rna_len = self.max_rna_len

		out["protein_seq"] = [str(self._require_key(b, "protein_seq")) for b in batch]
		out["protein_id"] = [self._resolve_protein_id(b) for b in batch]
		out["rna_id"] = [self._resolve_rna_id(b) for b in batch]

		# Binding score is shared with LDM soft-label conditioning.
		if self.binding_score_key is not None:
			if not all(self.binding_score_key in b for b in batch):
				raise KeyError(f"binding_score_key '{self.binding_score_key}' not found in all records")
			binding_score = torch.stack(
				[_to_tensor(b[self.binding_score_key], dtype=torch.float32).reshape(()) for b in batch],
				dim=0,
			)
			out["binding_score"] = binding_score
		
		out["rna_binding_sites"] = [b.get("rna_binding_sites", []) for b in batch]

		# RNA struct token labels
		out["rna_struct_token_labels"] = [
			_to_tensor(b.get("rna_struct_token_labels", []), dtype=torch.long) for b in batch
		]
		out["rna_struct_token_labels_padded"], _ = self._pad_1d_batch(
			out["rna_struct_token_labels"],
			pad_value=self.struct_token_pad_cfg.pad_value,
			max_len=max_rna_len,
		)

		return out

	def _build_dataloader(self, dataset: Dataset, is_train: bool) -> DataLoader[Any]:
		if self.bucket_by_rna_length:
			if not isinstance(dataset, DictDataset):
				raise TypeError("Length-based bucketing requires DictDataset")

			base_sampler: Sampler[int]
			if self.shuffle if is_train else False:
				base_sampler = RandomSampler(dataset)
			else:
				base_sampler = SequentialSampler(dataset)

			lengths = [self._resolve_rna_len(rec) for rec in dataset.records]
			batch_sampler = LengthAwareBatchSampler(
				sampler=base_sampler,
				lengths=lengths,
				batch_size=self.batch_size_per_device,
				shuffle=self.shuffle if is_train else False,
				drop_last=self.drop_last if is_train else False,
				bucket_size_multiplier=self.bucket_size_multiplier,
				seed=self.sampler_seed,
			)
			if is_train:
				self._train_batch_sampler = batch_sampler
			return DataLoader(
				dataset=dataset,
				num_workers=self.hparams.num_workers,
				pin_memory=self.hparams.pin_memory,
				batch_sampler=batch_sampler,
				collate_fn=self._collate,
			)

		return DataLoader(
			dataset=dataset,
			batch_size=self.batch_size_per_device,
			num_workers=self.hparams.num_workers,
			pin_memory=self.hparams.pin_memory,
			shuffle=self.shuffle if is_train else False,
			drop_last=self.drop_last if is_train else False,
			collate_fn=self._collate,
		)

	def train_dataloader(self) -> DataLoader[Any]:
		return self._build_dataloader(self.data_train, is_train=True)

	def on_train_epoch_start(self) -> None:
		if self._train_batch_sampler is not None and self.trainer is not None:
			self._train_batch_sampler.set_epoch(int(self.trainer.current_epoch))
			if hasattr(self._train_batch_sampler.sampler, "set_epoch"):
				self._train_batch_sampler.sampler.set_epoch(int(self.trainer.current_epoch))

	def val_dataloader(self) -> DataLoader[Any]:
		return self._build_dataloader(self.data_val, is_train=False)

	def test_dataloader(self) -> DataLoader[Any]:
		return self._build_dataloader(self.data_test, is_train=False)
