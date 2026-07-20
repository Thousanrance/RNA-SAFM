"""PyG datamodule for nucleotide micro-environment graphs.

The expected serialized file is a ``torch.save``-ed dictionary with split names
such as ``train`` / ``val`` / ``test`` mapped to lists of PyG ``Data`` objects.
Each sample is batched by ``torch_geometric.loader.DataLoader`` into a PyG
``Batch`` object so the LightningModule can operate directly on graph tensors.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.utils import pylogger

log = pylogger.RankedLogger(__name__)


class NTGDataset(Dataset):
	"""Simple map-style dataset backed by an in-memory list of PyG Data objects."""

	def __init__(self, records: list[Data]) -> None:
		self.records = records

	def __len__(self) -> int:
		return len(self.records)

	def __getitem__(self, idx: int) -> Data:
		return self.records[idx]


class NTGraphDataModule(LightningDataModule):
	"""Load nucleotide micro-environment graphs from a serialized torch file."""

	def __init__(
		self,
		data_path: str,
		batch_size: int = 8,
		num_workers: int = 0,
		pin_memory: bool = False,
		drop_last: bool = False,
	) -> None:
		super().__init__()
		self.save_hyperparameters(logger=False)

		self.data_train: Optional[Dataset] = None
		self.data_val: Optional[Dataset] = None
		self.data_test: Optional[Dataset] = None
		self.batch_size_per_device = batch_size

	@staticmethod
	def _normalize_split(split_data: Any) -> list[Data]:
		if split_data is None:
			return []
		if isinstance(split_data, list):
			return split_data
		if isinstance(split_data, Data):
			return [split_data]
		if isinstance(split_data, dict):
			keys = list(split_data.keys())
			if not keys:
				return []
			length = len(split_data[keys[0]])
			records: list[Data] = []
			for i in range(length):
				sample = {key: split_data[key][i] for key in keys}
				records.append(Data(**sample))
			return records
		raise TypeError(f"Unsupported split data type: {type(split_data)}")

	def prepare_data(self) -> None:
		pass

	def setup(self, stage: Optional[str] = None) -> None:
		if self.data_train is not None and self.data_val is not None and self.data_test is not None:
			return

		log.info(f"Loading dataset from {self.hparams.data_path}")
		raw = torch.load(self.hparams.data_path, mmap=True, weights_only=False)
		log.info("Dataset loaded. Processing splits...")
		if not isinstance(raw, dict):
			raise TypeError("ntg_dataset.pt must contain a dict of split names")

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
			log.warning("Found train/test splits but no val split. Reusing test split as val split.")
		else:
			raise KeyError("Could not find train/val/test splits in ntg_dataset.pt")

		self.data_train = NTGDataset(train_records)
		self.data_val = NTGDataset(val_records)
		self.data_test = NTGDataset(test_records)
		log.info(f"Dataset setup complete. Train/Val/Test sizes: {len(self.data_train)}/{len(self.data_val)}/{len(self.data_test)}")

	def train_dataloader(self) -> DataLoader:
		return DataLoader(
			dataset=self.data_train,
			batch_size=self.batch_size_per_device,
			shuffle=True,
			num_workers=self.hparams.num_workers,
			pin_memory=self.hparams.pin_memory,
			drop_last=self.hparams.drop_last,
		)

	def val_dataloader(self) -> DataLoader:
		return DataLoader(
			dataset=self.data_val,
			batch_size=self.batch_size_per_device,
			shuffle=False,
			num_workers=self.hparams.num_workers,
			pin_memory=self.hparams.pin_memory,
			drop_last=False,
		)

	def test_dataloader(self) -> DataLoader:
		return DataLoader(
			dataset=self.data_test,
			batch_size=self.batch_size_per_device,
			shuffle=False,
			num_workers=self.hparams.num_workers,
			pin_memory=self.hparams.pin_memory,
			drop_last=False,
		)