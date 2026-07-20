from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import pickle
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable

import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.rbpfm_module import RBPFMModule
from src.models.rnalm_module import RNALMModule
from src.utils import fix_random_seed


@dataclass
class ProteinRecord:
	protein_id: str
	protein_seq: str
	pro_emb: torch.Tensor
	pro_mask: torch.Tensor | None


@dataclass
class SampleItem:
	protein_id: str
	protein_seq: str
	sample_index: int
	rna_seq: str
	pred_ba: float | None
	attempt: int


class MetricPlugin:
	name: str = "metric"

	def compute(self, items: list[SampleItem]) -> float:
		raise NotImplementedError


class MeanBAMetric(MetricPlugin):
	name = "mean_pred_binding_score"

	def compute(self, items: list[SampleItem]) -> float:
		vals = [x.pred_ba for x in items if x.pred_ba is not None]
		if not vals:
			return float("nan")
		return float(sum(vals) / len(vals))

class MeanAttemptMetric(MetricPlugin):
	name = "mean_attempts"

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return float("nan")
		valid_attempts = [x.attempt for x in items if x.attempt > 0]
		if not valid_attempts:
			return float("nan")
		return float(sum(valid_attempts) / len(valid_attempts))


class UniqueRatioMetric(MetricPlugin):
	name = "unique_ratio"

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return 0.0
		return float(len({x.rna_seq for x in items}) / len(items))


class MeanGCContentMetric(MetricPlugin):
	name = "mean_gc_content"

	@staticmethod
	def _gc_fraction(seq: str) -> float:
		if not seq:
			return 0.0
		gc = seq.count("G") + seq.count("C")
		return float(gc / len(seq))

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return 0.0
		return float(sum(self._gc_fraction(x.rna_seq) for x in items) / len(items))


class MeanEnergyMetric(MetricPlugin):
	name = "mean_energy"

	def __init__(self) -> None:
		self._use_vienna = False
		self._RNA = None
		try:
			import RNA  # type: ignore

			self._RNA = RNA
			self._use_vienna = True
		except Exception:
			self._use_vienna = False

	def _energy(self, seq: str) -> float:
		if not seq:
			return 0.0
		if self._use_vienna and self._RNA is not None:
			structure, mfe = self._RNA.fold(seq)
			_ = structure
			return float(mfe)

		gc = seq.count("G") + seq.count("C")
		au = len(seq) - gc
		return float(-(3.0 * gc + 2.0 * au) / max(len(seq), 1))

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return 0.0
		return float(sum(self._energy(x.rna_seq) for x in items) / len(items))


class MeanPairwiseDiversityMetric(MetricPlugin):
	name = "mean_pairwise_diversity"

	@staticmethod
	def _hamming_like(a: str, b: str) -> float:
		max_len = max(len(a), len(b), 1)
		min_len = min(len(a), len(b))
		diff = sum(1 for i in range(min_len) if a[i] != b[i]) + (max_len - min_len)
		return float(diff / max_len)

	def compute(self, items: list[SampleItem]) -> float:
		n = len(items)
		if n <= 1:
			return 0.0
		total = 0.0
		cnt = 0
		for i in range(n):
			for j in range(i + 1, n):
				total += self._hamming_like(items[i].rna_seq, items[j].rna_seq)
				cnt += 1
		return float(total / max(cnt, 1))


class SuccessRateMetric(MetricPlugin):
	name = "success_rate"

	def __init__(self, num_samples_per_protein: int = 100) -> None:
		self.num_samples_per_protein = num_samples_per_protein

	def compute(self, items: list[SampleItem]) -> float:
		return len(items) / self.num_samples_per_protein if self.num_samples_per_protein > 0 else -1.0


class AverageNearestNeighborSimilarityMetric(MetricPlugin):
	name = "ann_similarity_train"

	def __init__(self, similarity_cache: "ProteinSimilarityCache") -> None:
		self.similarity_cache = similarity_cache

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return float("nan")
		protein_seq = items[0].protein_seq
		generated_rnas = [x.rna_seq for x in items if x.rna_seq]
		best_sims = self.similarity_cache.get_best_sims(protein_seq, generated_rnas)
		return average_from_best_sims(best_sims)


class NoveltyAtTauMetric(MetricPlugin):
	def __init__(self, similarity_cache: "ProteinSimilarityCache", tau: float) -> None:
		self.similarity_cache = similarity_cache
		self.tau = tau
		self.name = f"novelty_at_{str(tau).replace('.', '_')}"

	def compute(self, items: list[SampleItem]) -> float:
		if not items:
			return float("nan")
		protein_seq = items[0].protein_seq
		generated_rnas = [x.rna_seq for x in items if x.rna_seq]
		best_sims = self.similarity_cache.get_best_sims(protein_seq, generated_rnas)
		return novelty_from_best_sims(best_sims, self.tau)


class ProteinSimilarityCache:
	def __init__(self, protein_to_train_rna: Dict[str, list[str]]) -> None:
		self.protein_to_train_rna = protein_to_train_rna
		self._cache: Dict[tuple[str, tuple[str, ...]], list[float]] = {}

	def get_best_sims(self, protein_seq: str, generated_rnas: list[str]) -> list[float]:
		key = (protein_seq, tuple(generated_rnas))
		cached = self._cache.get(key)
		if cached is not None:
			return cached

		train_rnas = self.protein_to_train_rna.get(protein_seq, [])
		best_sims = nearest_neighbor_similarities(generated_rnas, train_rnas)
		self._cache[key] = best_sims
		return best_sims


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Conditioned RNA sampling with RBPFM + RNALM scoring")
	p.add_argument("--protein_pt", type=str, required=True, help="PT/PKL file with protein conditions")
	p.add_argument("--pro_emb_key", type=str, default="pro_avg_emb", help="Key name for protein embedding in input records")
	p.add_argument("--rbpfm_ckpt", type=str, required=True, help="RBPFM checkpoint path")
	p.add_argument("--rnalm_ckpt", type=str, required=True, help="RNALM checkpoint path")
	p.add_argument("--num_samples_per_protein", type=int, default=100)
	p.add_argument("--max_resample_attempts", type=int, default=5, help="Maximum resampling attempts per batch if sampling fails")
	p.add_argument("--rna_min_len", type=int, default=1, help="Minimum visible RNA length for each sample")
	p.add_argument("--rna_max_len", type=int, default=331, help="Maximum visible RNA length for each sample")
	p.add_argument("--reference_binding_score", type=float, default=-2.0, help="Reference binding score value for classifier-free guidance")
	p.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
	p.add_argument("--step_size", type=float, default=0.1, help="Euler solver step size")
	p.add_argument(
		"--forbidden_tokens",
		type=str,
		default="",
		help="Comma-separated tokens forbidden during generation, e.g. 'N,<mask>'. Empty means no forbidden token.",
	)
	p.add_argument("--device", type=str, default="cpu")
	p.add_argument("--seed", type=int, default=42)
	p.add_argument(
		"--skip_global_similarity",
		action="store_true",
		help="Skip global generated-vs-train similarity/novelty calculations",
	)
	return p.parse_args()


def parse_forbidden_tokens(raw: str) -> list[str] | None:
	text = str(raw).strip()
	if not text:
		return None
	tokens: list[str] = []
	for part in text.split(","):
		token = part.strip()
		if not token:
			continue
		tokens.append(token)
	return tokens if tokens else None


def resolve_forbidden_token_ids(tokenizer: Any, forbidden_tokens: list[str] | None) -> list[int] | None:
	if not forbidden_tokens:
		return None

	resolved: list[int] = []
	convert = getattr(tokenizer, "convert_tokens_to_ids", None)
	vocab = tokenizer.get_vocab() if callable(getattr(tokenizer, "get_vocab", None)) else {}
	unk_id = getattr(tokenizer, "unk_token_id", None)

	for tok in forbidden_tokens:
		token_id: int | None = None
		if callable(convert):
			converted = convert(tok)
			if isinstance(converted, int) and converted >= 0 and (unk_id is None or converted != int(unk_id)):
				token_id = int(converted)

		if token_id is None and isinstance(vocab, dict) and tok in vocab:
			v = vocab[tok]
			if isinstance(v, int) and v >= 0:
				token_id = int(v)

		if token_id is None:
			raise ValueError(f"Token '{tok}' not found in tokenizer vocabulary")

		if token_id not in resolved:
			resolved.append(token_id)

	return resolved if resolved else None


def setup_logger(log_path: Path) -> logging.Logger:
	logger = logging.getLogger("sample")
	logger.setLevel(logging.INFO)
	logger.handlers.clear()

	formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

	fh = logging.FileHandler(log_path)
	fh.setFormatter(formatter)
	logger.addHandler(fh)

	sh = logging.StreamHandler()
	sh.setFormatter(formatter)
	logger.addHandler(sh)

	return logger


def _clean_rna_sequence(seq: Any) -> str:
	text = str(seq).strip().upper().replace(" ", "")
	return text

def _check_valid_rna(seq: str) -> bool:
	if seq is None or seq == '':
		return False
	for ch in seq:
		if ch not in {"A", "C", "G", "U"}:
			return False
	return True

def _records_from_dict_of_lists(split_data: Dict[str, Any]) -> list[Dict[str, Any]]:
	keys = list(split_data.keys())
	if not keys:
		return []
	n = len(split_data[keys[0]])
	return [{k: split_data[k][i] for k in keys} for i in range(n)]


def _normalize_to_records(obj: Any) -> list[Dict[str, Any]]:
	if isinstance(obj, list):
		return obj
	if isinstance(obj, dict):
		return _records_from_dict_of_lists(obj)
	raise TypeError(f"Unsupported data block type: {type(obj)}")


def load_protein_inputs(path: Path) -> Dict[str, Any]:
	if path.suffix.lower() in {".pkl", ".pickle"}:
		with path.open("rb") as f:
			raw = pickle.load(f)
	else:
		raw = torch.load(path, mmap=True)

	if not isinstance(raw, dict):
		raise TypeError(f"Expected dict payload in {path}, got {type(raw)}")

	if len(raw) == 1 and "sample" in raw and isinstance(raw["sample"], dict):
		return raw["sample"]

	return raw


def load_records(path: Path) -> list[Dict[str, Any]]:
	raw = load_protein_inputs(path)

	if isinstance(raw, dict) and "sample" in raw:
		return _normalize_to_records(raw["sample"])

	raise TypeError(f"Unsupported PT payload structure: {type(raw)}")


def require_key(d: Dict[str, Any], key: str) -> Any:
	if key not in d:
		print(d.keys())
		raise KeyError(f"Required key '{key}' not found in sampling record")
	return d[key]


def to_tensor(x: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
	if isinstance(x, torch.Tensor):
		return x if dtype is None else x.to(dtype=dtype)
	t = torch.as_tensor(x)
	return t if dtype is None else t.to(dtype=dtype)


def normalize_record(rec: Dict[str, Any], pro_emb_key: str) -> ProteinRecord:
	protein_id = str(require_key(rec, "protein_id"))
	protein_seq = str(rec.get("protein_seq", ""))
	pro_emb = to_tensor(require_key(rec, pro_emb_key), dtype=torch.float32)
	pro_mask = rec.get("pro_mask")
	if pro_mask is not None:
		pro_mask = to_tensor(pro_mask, dtype=torch.bool)

	if pro_emb.ndim not in {1, 2, 3}:
		raise ValueError(f"Expected protein embedding shape 1D/2D/3D, got {tuple(pro_emb.shape)}")

	return ProteinRecord(
		protein_id=protein_id,
		protein_seq=protein_seq,
		pro_emb=pro_emb,
		pro_mask=pro_mask,
	)


def ensure_dir(base_ckpt: Path) -> Path:
	ts = datetime.now().strftime("%Y%m%d_%H%M%S")
	out_dir = base_ckpt.parent / f"sample_{ts}"
	out_dir.mkdir(parents=True, exist_ok=False)
	return out_dir


def levenshtein_distance(a: str, b: str) -> int:
	if a == b:
		return 0
	if not a:
		return len(b)
	if not b:
		return len(a)

	if len(a) > len(b):
		a, b = b, a

	prev = list(range(len(a) + 1))
	for i, cb in enumerate(b, start=1):
		curr = [i]
		for j, ca in enumerate(a, start=1):
			cost = 0 if ca == cb else 1
			curr.append(
				min(
					curr[j - 1] + 1,
					prev[j] + 1,
					prev[j - 1] + cost,
				)
			)
		prev = curr
	return prev[-1]


def normalized_similarity(a: str, b: str) -> float:
	max_len = max(len(a), len(b), 1)
	dist = levenshtein_distance(a, b)
	return float(1.0 - (dist / max_len))


def nearest_neighbor_similarities(generated: list[str], references: list[str]) -> list[float]:
	if not generated:
		return []
	if not references:
		return [0.0 for _ in generated]

	best_sims: list[float] = []
	for seq in generated:
		best_sims.append(max(normalized_similarity(seq, ref) for ref in references))
	return best_sims


def average_from_best_sims(best_sims: list[float]) -> float:
	if not best_sims:
		return float("nan")
	return float(sum(best_sims) / len(best_sims))


def novelty_from_best_sims(best_sims: list[float], tau: float) -> float:
	if not best_sims:
		return float("nan")
	novel_cnt = sum(1 for s in best_sims if s < tau)
	return float(novel_cnt / len(best_sims))


def rna_length_stats(seqs: list[str]) -> Dict[str, float]:
	lengths = [len(s) for s in seqs]
	if not lengths:
		return {
			"mean": float("nan"),
			"max": float("nan"),
			"min": float("nan"),
			"std": float("nan"),
		}
	mean_len = float(sum(lengths) / len(lengths))
	var_len = float(sum((x - mean_len) ** 2 for x in lengths) / len(lengths))
	std_len = float(math.sqrt(var_len))
	return {
		"mean": mean_len,
		"max": float(max(lengths)),
		"min": float(min(lengths)),
		"std": std_len,
	}


def _normalize_rna_list(values: Any) -> list[str]:
	if isinstance(values, (list, tuple)):
		out: list[str] = []
		for v in values:
			if v is None:
				continue
			s = _clean_rna_sequence(v)
			if s and s not in out:
				out.append(s)
		return out
	if values is None:
		return []
	s = _clean_rna_sequence(values)
	return [s] if s else []


def load_protein_to_train_rna(raw_records: list[Dict[str, Any]]) -> Dict[str, list[str]]:
	if not isinstance(raw_records, list):
		raise TypeError(f"Expected list of dicts, got {type(raw_records)}")

	out: Dict[str, list[str]] = {}
	for r in raw_records:
		protein_seq = r["protein_seq"]
		out[protein_seq] = _normalize_rna_list(r["rna_list"])
	return out


def write_generation_csv(path: Path, items: Iterable[SampleItem]) -> None:
	fieldnames = ["protein_id", "sample_index", "rna_seq", "protein_seq", "pred_binding_score"]
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for item in items:
			pred_score = "" if item.pred_ba is None else f"{item.pred_ba:.6f}"
			writer.writerow(
				{
					"protein_id": item.protein_id,
					"sample_index": item.sample_index,
					"rna_seq": item.rna_seq,
					"protein_seq": item.protein_seq,
					"pred_binding_score": pred_score,
				}
			)


def write_metric_csv(path: Path, rows: list[Dict[str, Any]], metric_names: list[str]) -> None:
	fieldnames = ["protein_id"] + metric_names
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow(row)


def deduplicate_by_protein(records: list[ProteinRecord]) -> list[ProteinRecord]:
	seen: set[str] = set()
	out: list[ProteinRecord] = []
	for rec in records:
		if rec.protein_seq in seen:
			continue
		seen.add(rec.protein_seq)
		out.append(rec)
	return out


def load_models(
	rbpfm_ckpt: Path,
	rnalm_ckpt: Path,
	device: torch.device,
	logger: logging.Logger,
) -> tuple[RBPFMModule, RNALMModule]:
	logger.info("Loading RBPFM checkpoint from %s", rbpfm_ckpt)
	rbpfm = RBPFMModule.load_from_checkpoint(str(rbpfm_ckpt), map_location=device)
	rbpfm.eval().to(device)

	logger.info("Loading RNALM checkpoint from %s", rnalm_ckpt)
	rnalm = RNALMModule.load_from_checkpoint(str(rnalm_ckpt), map_location=device)
	rnalm.eval().to(device)

	if getattr(rnalm, "binding_score_predictor", None) is None:
		raise ValueError("RNALM checkpoint does not contain binding_score_predictor")

	return rbpfm, rnalm


def validate_length_bounds(args: argparse.Namespace) -> None:
	if args.rna_min_len <= 0:
		raise ValueError("rna_min_len must be positive")
	if args.rna_max_len < args.rna_min_len:
		raise ValueError("rna_max_len must be greater than or equal to rna_min_len")


def sample_visible_length(rna_min_len: int, rna_max_len: int, device: torch.device) -> int:
	return int(torch.randint(low=rna_min_len, high=rna_max_len + 1, size=(1,), device=device).item())


def repeat_protein_context(
	rec: ProteinRecord,
	batch_size: int,
	device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
	pro_emb = to_tensor(rec.pro_emb, dtype=torch.float32).to(device)
	if pro_emb.ndim == 1:
		pro_emb = pro_emb.view(1, 1, -1)
	elif pro_emb.ndim == 2:
		pro_emb = pro_emb.unsqueeze(0)
	elif pro_emb.ndim != 3:
		raise ValueError(f"Expected protein embedding shape 1D/2D/3D, got {tuple(pro_emb.shape)}")

	if pro_emb.shape[0] == 1 and batch_size > 1:
		pro_emb = pro_emb.repeat(batch_size, 1, 1)
	elif pro_emb.shape[0] != batch_size:
		raise ValueError(
			f"Condition batch size mismatch: got {pro_emb.shape[0]} protein embeddings for {batch_size} RNA sequences"
		)

	pro_mask = rec.pro_mask
	if pro_mask is None:
		pro_mask = torch.ones(pro_emb.shape[:2], dtype=torch.bool, device=device)
	else:
		pro_mask = to_tensor(pro_mask, dtype=torch.bool).to(device)
		if pro_mask.ndim == 1:
			pro_mask = pro_mask.unsqueeze(0)
		if pro_mask.shape[0] == 1 and batch_size > 1:
			pro_mask = pro_mask.repeat(batch_size, 1)
		elif pro_mask.shape[0] != batch_size:
			raise ValueError(
				f"pro_mask batch size mismatch: got {pro_mask.shape[0]} masks for {batch_size} samples"
			)

	return pro_emb, pro_mask


@torch.no_grad()
def predict_binding_scores(
	rnalm: RNALMModule,
	protein_rec: ProteinRecord,
	rna_seqs: list[str],
	device: torch.device,
) -> list[float]:
	if not rna_seqs:
		return []

	pro_emb, pro_mask = repeat_protein_context(protein_rec, len(rna_seqs), device)
	encoded = rnalm._tokenize_rna(rna_seqs)
	encoded = {key: value.to(device) for key, value in encoded.items()}

	outputs = rnalm.rna_lm(
		input_ids=encoded["input_ids"],
		attention_mask=encoded.get("attention_mask"),
		output_hidden_states=True,
		return_dict=True,
	)
	hidden_states = getattr(outputs, "hidden_states", None)
	if hidden_states is None or len(hidden_states) == 0:
		raise RuntimeError("RNAFM did not return hidden states; set output_hidden_states=True")

	rna_hidden = hidden_states[-1]
	protein_feats = rnalm._encode_protein({"pro_emb": pro_emb, "pro_mask": pro_mask})
	binding_score = rnalm.binding_score_predictor(
		rna_emb=rna_hidden,
		protein_feats=protein_feats,
		rna_emb_mask=encoded.get("attention_mask"),
	).view(-1)
	return [float(v.item()) for v in binding_score.detach().cpu()]


def build_metric_plugins(protein_to_train_rna: Dict[str, list[str]], args) -> list[MetricPlugin]:
	similarity_cache = ProteinSimilarityCache(protein_to_train_rna)
	return [
		MeanBAMetric(),
		MeanAttemptMetric(),
		UniqueRatioMetric(),
		MeanGCContentMetric(),
		MeanEnergyMetric(),
		MeanPairwiseDiversityMetric(),
		SuccessRateMetric(num_samples_per_protein=args.num_samples_per_protein),
		AverageNearestNeighborSimilarityMetric(similarity_cache),
		NoveltyAtTauMetric(similarity_cache, tau=0.8),
		NoveltyAtTauMetric(similarity_cache, tau=0.9),
	]


def main() -> None:
	args = parse_args()
	forbidden_tokens = parse_forbidden_tokens(args.forbidden_tokens)
	fix_random_seed(args.seed)
	validate_length_bounds(args)

	rbpfm_ckpt = Path(args.rbpfm_ckpt).resolve()
	rnalm_ckpt = Path(args.rnalm_ckpt).resolve()
	protein_pt = Path(args.protein_pt).resolve()
	
	if rbpfm_ckpt == rnalm_ckpt:
		raise ValueError("rbpfm_ckpt and rnalm_ckpt must be different paths")
	if not rbpfm_ckpt.exists():
		raise FileNotFoundError(f"RBPFM checkpoint not found: {rbpfm_ckpt}")
	if not rnalm_ckpt.exists():
		raise FileNotFoundError(f"RNALM checkpoint not found: {rnalm_ckpt}")
	if not protein_pt.exists():
		raise FileNotFoundError(f"Protein input file not found: {protein_pt}")
	
	out_dir = ensure_dir(rbpfm_ckpt)
	logger = setup_logger(out_dir / "sampling.log")
	logger.info("Starting sampling with args: %s", json.dumps(vars(args), indent=2))

	total_samples = args.num_samples_per_protein
	special_tokens = 2
	logger.info("Output directory: %s", out_dir)
	logger.info("Input protein file: %s", protein_pt)
	logger.info("RBPFM checkpoint: %s", rbpfm_ckpt)
	logger.info("RNALM checkpoint: %s", rnalm_ckpt)
	logger.info(
		"Sampling plan per protein: total=%d",
		total_samples,
	)
	logger.info(
		"Length convention: visible RNA length in [%d, %d], decoder token length adds %d special tokens",
		args.rna_min_len,
		args.rna_max_len,
		special_tokens,
	)
	logger.info("Reference binding score for guidance: %.6f", args.reference_binding_score)
	logger.info("cfg_scale: %.6f", args.cfg_scale)
	logger.info("step_size: %.6f", args.step_size)
	logger.info("forbidden_tokens: %s", "none" if forbidden_tokens is None else forbidden_tokens)

	device = torch.device(args.device)
	logger.info("Using device: %s", device)

	rbpfm, rnalm = load_models(rbpfm_ckpt, rnalm_ckpt, device, logger)
	forbidden_token_ids = resolve_forbidden_token_ids(rbpfm.rna_tokenizer, forbidden_tokens)
	logger.info("resolved_forbidden_token_ids: %s", "none" if forbidden_token_ids is None else forbidden_token_ids)

	raw_records = load_records(protein_pt)
	protein_records = [normalize_record(r, args.pro_emb_key) for r in raw_records]
	# protein_records = deduplicate_by_protein(protein_records)
	logger.info("Loaded %d unique proteins", len(protein_records))

	protein_to_train_rna = load_protein_to_train_rna(raw_records)
	plugins = build_metric_plugins(protein_to_train_rna, args)
	metric_names = [m.name for m in plugins]

	all_samples: list[SampleItem] = []
	all_success_samples: list[SampleItem] = []
	protein_metric_rows: list[Dict[str, Any]] = []

	with torch.no_grad():
		for idx, rec in enumerate(protein_records):
			train_rnas = protein_to_train_rna.get(rec.protein_seq, [])
			
			reference_binding_score = args.reference_binding_score

			# items: list[SampleItem] = []
			success_items: list[SampleItem] = []
			# 一条一条地生成，遇到失败的就重试，直到达到最大重试次数
			for idx in range(total_samples):

				success_at_which_attempt = None

				for attempt in range(args.max_resample_attempts):
					visible_length = sample_visible_length(args.rna_min_len, args.rna_max_len, device)
					token_len = visible_length + special_tokens

					pro_emb, pro_mask = repeat_protein_context(rec, batch_size=1, device=device)

					sampled = rbpfm.sample(
						pro_emb=pro_emb,
						pro_mask=pro_mask,
						num_samples=1,
						seq_len=token_len,
						step_size=args.step_size,
						guidance_scale=args.cfg_scale,
						binding_score=reference_binding_score,
						forbidden_token_ids=forbidden_token_ids,
						device=device,
					)
					# print(sampled)
					seq = rbpfm.decode_samples(sampled)[0]
					# print(seq)
					seq = _clean_rna_sequence(seq)
					# print(seq)

					if _check_valid_rna(seq):
						logger.info(
							"Successfully sampled valid RNA for protein %s at sample index %d (attempt %d/%d): %s",
							rec.protein_id,
							idx,
							attempt + 1,
							args.max_resample_attempts,
							seq,
						)
						success_at_which_attempt = attempt + 1
						break
					else:	
						logger.warning(
							"Invalid RNA sampled for protein %s at sample index %d (attempt %d/%d): %s",
							rec.protein_id,
							idx,
							attempt + 1,
							args.max_resample_attempts,
							seq,
						)
						seq = ""
				
				item = SampleItem(
					protein_id=rec.protein_id,
					protein_seq=rec.protein_seq,
					sample_index=idx,
					rna_seq=seq,
					pred_ba=predict_binding_scores(rnalm, rec, [seq], device)[0] if seq else None,
					attempt=success_at_which_attempt if success_at_which_attempt is not None else -1,
				)
				# items.append(item)
				all_samples.append(item)
				if item.rna_seq != "":
					success_items.append(item)
					all_success_samples.append(item)
				logger.info(
					"protein=%s sample=%d rna_seq=%s pred_ba=%s attempts=%d",
					rec.protein_id,
					idx,
					item.rna_seq,
					"" if item.pred_ba is None else f"{item.pred_ba:.6f}",
					item.attempt
				)

			# 计算每个蛋白质的指标
			row: Dict[str, Any] = {"protein_id": rec.protein_id}
			for plugin in plugins:
				metric_val = plugin.compute(success_items)
				row[plugin.name] = f"{metric_val:.6f}" if not math.isnan(metric_val) else "nan"
			protein_metric_rows.append(row)

			logger.info(
				"Processed protein %d/%d: %s",
				idx + 1,
				len(protein_records),
				rec.protein_id,
			)

	sample_csv = out_dir / "generated_samples.csv"
	metric_csv = out_dir / "protein_metrics.csv"
	write_generation_csv(sample_csv, all_samples)
	write_metric_csv(metric_csv, protein_metric_rows, metric_names)

	global_means: Dict[str, float] = {}
	for metric_name in metric_names:
		vals = [float(row[metric_name]) for row in protein_metric_rows if row[metric_name] != "nan"]
		global_means[metric_name] = float(sum(vals) / max(len(vals), 1)) if vals else float("nan")

	all_generated_rna = [x.rna_seq for x in all_success_samples if x.rna_seq]
	rna_len_stats = rna_length_stats(all_generated_rna)
	global_means["generated_rna_length_mean"] = rna_len_stats["mean"]
	global_means["generated_rna_length_max"] = rna_len_stats["max"]
	global_means["generated_rna_length_min"] = rna_len_stats["min"]
	global_means["generated_rna_length_std"] = rna_len_stats["std"]

	all_train_rna_set: set[str] = set()
	for seqs in protein_to_train_rna.values():
		all_train_rna_set.update(seqs)

	if args.skip_global_similarity:
		global_generated_vs_train_ann_similarity: float | str = "not_calc"
		global_generated_vs_train_novelty_at_0_8: float | str = "not_calc"
		global_generated_vs_train_novelty_at_0_9: float | str = "not_calc"
	else:
		all_train_rna = list(all_train_rna_set)
		global_best_sims = nearest_neighbor_similarities(all_generated_rna, all_train_rna)
		global_generated_vs_train_ann_similarity = average_from_best_sims(global_best_sims)
		global_generated_vs_train_novelty_at_0_8 = novelty_from_best_sims(global_best_sims, tau=0.8)
		global_generated_vs_train_novelty_at_0_9 = novelty_from_best_sims(global_best_sims, tau=0.9)

	summary_path = out_dir / "summary.json"
	with summary_path.open("w", encoding="utf-8") as f:
		json.dump(
			{
				"num_proteins": len(protein_records),
				"num_samples_per_protein": total_samples,
				"num_total_samples": len(all_samples),
				"num_success_samples": len(all_success_samples),
				"global_generated_rna_length_stats": rna_len_stats,
				"reference_binding_score": reference_binding_score,
				"cfg_scale": args.cfg_scale,
				"step_size": args.step_size,
				"forbidden_tokens": forbidden_tokens if forbidden_tokens is not None else "none",
				"resolved_forbidden_token_ids": forbidden_token_ids if forbidden_token_ids is not None else "none",
				"global_mean_metrics": global_means,
				"global_generated_vs_train_ann_similarity": global_generated_vs_train_ann_similarity,
				"global_generated_vs_train_novelty_at_0_8": global_generated_vs_train_novelty_at_0_8,
				"global_generated_vs_train_novelty_at_0_9": global_generated_vs_train_novelty_at_0_9,
				"files": {
					"generated_samples_csv": str(sample_csv),
					"protein_metrics_csv": str(metric_csv),
					"log": str(out_dir / "sampling.log"),
				},
			},
			f,
			indent=2,
			ensure_ascii=True,
		)

	logger.info("Saved sample table: %s", sample_csv)
	logger.info("Saved per-protein metrics: %s", metric_csv)
	logger.info("Saved summary: %s", summary_path)
	logger.info("Global generated RNA length stats: %s", json.dumps(rna_len_stats, ensure_ascii=True))
	logger.info("Global mean metrics: %s", json.dumps(global_means, ensure_ascii=True))
	if args.skip_global_similarity:
		logger.info("Global generated-vs-train similarity metrics: not_calc")
	else:
		logger.info(
			"Global generated-vs-train ANN similarity: %s",
			"nan"
			if math.isnan(global_generated_vs_train_ann_similarity)
			else f"{global_generated_vs_train_ann_similarity:.6f}",
		)
		logger.info(
			"Global generated-vs-train Novelty@0.8: %s",
			"nan"
			if math.isnan(global_generated_vs_train_novelty_at_0_8)
			else f"{global_generated_vs_train_novelty_at_0_8:.6f}",
		)
		logger.info(
			"Global generated-vs-train Novelty@0.9: %s",
			"nan"
			if math.isnan(global_generated_vs_train_novelty_at_0_9)
			else f"{global_generated_vs_train_novelty_at_0_9:.6f}",
		)


if __name__ == "__main__":
	main()
