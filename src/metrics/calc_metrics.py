from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable
from tqdm import tqdm


@dataclass
class SampleItem:
	protein_id: str
	protein_seq: str
	sample_index: int
	rna_seq: str
	attempt: int
	pred_ba: float | None


class MetricPlugin:
	name: str = "metric"

	def compute(self, items: list[SampleItem]) -> float:
		raise NotImplementedError


class MeanBAMetric(MetricPlugin):
	name = "mean_pred_ba"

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
			raise ImportError("ViennaRNA package not available, falling back to simple energy estimation. Install ViennaRNA for more accurate folding energy calculations.")

	def _energy(self, seq: str) -> float:
		if not seq:
			return 0.0
		if self._use_vienna:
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
		protein_id = items[0].protein_id
		generated_rnas = [x.rna_seq for x in items if x.rna_seq]
		best_sims = self.similarity_cache.get_best_sims(protein_id, generated_rnas)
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
	p = argparse.ArgumentParser(description="Re-calculate metrics from generated_samples.csv")
	p.add_argument("--generated_samples_csv", type=str, required=True)
	p.add_argument("--protein_pt", type=str, required=True)
	p.add_argument(
		"--skip_global_similarity",
		action="store_true",
		help="Skip global generated-vs-train similarity/novelty calculations",
	)

	return p.parse_args()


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


def average_nearest_neighbor_similarity(generated: list[str], references: list[str]) -> float:
	best_sims = nearest_neighbor_similarities(generated, references)
	return average_from_best_sims(best_sims)


def novelty_at_tau(generated: list[str], references: list[str], tau: float) -> float:
	best_sims = nearest_neighbor_similarities(generated, references)
	return novelty_from_best_sims(best_sims, tau)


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

def _clean_rna_sequence(seq: Any) -> str:
	text = str(seq).strip().upper().replace(" ", "")
	return text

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


def load_protein_to_train_rna(raw_records: list[Dict[str, Any]]) -> Dict[str, list[str]]:
	if not isinstance(raw_records, list):
		raise TypeError(f"Expected list of dicts, got {type(raw_records)}")

	out: Dict[str, list[str]] = {}
	for r in raw_records:
		protein_seq = r["protein_seq"]
		out[protein_seq] = _normalize_rna_list(r["rna_list"])
	return out


def parse_pred_ba(value: str | None) -> float | None:
	if value is None:
		return None
	s = str(value).strip().lower()
	if s in {"", "nan", "none", "null"}:
		return None
	return float(value)


def load_generated_samples(path: Path) -> list[SampleItem]:
	items: list[SampleItem] = []
	success_items: list[SampleItem] = []
	with path.open("r", newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		required = {"protein_id", "protein_seq", "sample_index", "rna_seq"}
		missing = [k for k in required if k not in (reader.fieldnames or [])]
		if missing:
			raise KeyError(f"Missing columns in generated csv: {missing}")

		for row in reader:
			if row["rna_seq"] == "":
				continue

			items.append(
				SampleItem(
					protein_id=str(row["protein_id"]),
					protein_seq=str(row["protein_seq"]),
					sample_index=int(row["sample_index"]),
					rna_seq=str(row["rna_seq"]).strip().upper(),
					attempt=int(row.get("attempt", 1)),
					pred_ba=parse_pred_ba(row.get("pred_binding_score", 0.0)),
				)
			)
			
	return items


def build_metric_plugins(protein_to_train_rna: Dict[str, list[str]]) -> list[MetricPlugin]:
	similarity_cache = ProteinSimilarityCache(protein_to_train_rna)
	return [
		MeanBAMetric(),
		MeanAttemptMetric(),
		UniqueRatioMetric(),
		MeanGCContentMetric(),
		MeanEnergyMetric(),
		MeanPairwiseDiversityMetric(),
		SuccessRateMetric(num_samples_per_protein=100),  # Adjust this if needed
		AverageNearestNeighborSimilarityMetric(similarity_cache),
		NoveltyAtTauMetric(similarity_cache, tau=0.8),
		NoveltyAtTauMetric(similarity_cache, tau=0.9),
	]


def write_metric_csv(path: Path, rows: list[Dict[str, Any]], metric_names: list[str]) -> None:
	fieldnames = ["protein_id"] + metric_names
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow(row)


def group_by_protein(items: Iterable[SampleItem]) -> Dict[str, list[SampleItem]]:
	out: Dict[str, list[SampleItem]] = {}
	for item in items:
		out.setdefault(item.protein_id, []).append(item)
	return out


def load_json_or_empty(path: Path) -> Dict[str, Any]:
	if not path.exists():
		return {}
	with path.open("r", encoding="utf-8") as f:
		payload = json.load(f)
	if not isinstance(payload, dict):
		raise TypeError(f"Expected dict payload in summary json, got {type(payload)}")
	return payload


def main() -> None:
	args = parse_args()

	generated_csv = Path(args.generated_samples_csv).resolve()
	protein_pt = Path(args.protein_pt).resolve()
	protein_metrics_csv = generated_csv.parent / "protein_metrics_recalc.csv"
	summary_json_in = generated_csv.parent / "summary.json"
	summary_json_out = summary_json_in.parent / "summary_recalc.json"

	if not generated_csv.exists():
		raise FileNotFoundError(f"generated_samples_csv not found: {generated_csv}")
	if not protein_pt.exists():
		raise FileNotFoundError(f"protein_pt not found: {protein_pt}")

	success_samples = load_generated_samples(generated_csv)
	protein_records = load_records(protein_pt)
	protein_to_train_rna = load_protein_to_train_rna(protein_records)
	by_protein = group_by_protein(success_samples)

	plugins = build_metric_plugins(protein_to_train_rna)
	metric_names = [m.name for m in plugins]

	protein_metric_rows: list[Dict[str, Any]] = []
	for protein_id, items in tqdm(by_protein.items(), desc="Computing protein metrics"):
		row: Dict[str, Any] = {"protein_id": protein_id}
		for plugin in plugins:
			metric_val = plugin.compute(items)
			row[plugin.name] = f"{metric_val:.6f}" if not math.isnan(metric_val) else "nan"
		protein_metric_rows.append(row)

	write_metric_csv(protein_metrics_csv, protein_metric_rows, metric_names)
	print("Computed per-protein metrics, now computing global metrics...")

	global_means: Dict[str, float] = {}
	for metric_name in metric_names:
		vals = [float(row[metric_name]) for row in protein_metric_rows if row[metric_name] != "nan"]
		global_means[metric_name] = float(sum(vals) / len(vals)) if vals else float("nan")

	all_generated_rna = [x.rna_seq for x in success_samples if x.rna_seq]
	rna_len_stats = rna_length_stats(all_generated_rna)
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

	summary_payload = load_json_or_empty(summary_json_in)
	summary_payload["global_mean_metrics"] = global_means
	summary_payload["global_generated_rna_length_stats"] = rna_len_stats
	summary_payload["global_generated_vs_train_ann_similarity"] = global_generated_vs_train_ann_similarity
	summary_payload["global_generated_vs_train_novelty_at_0_8"] = global_generated_vs_train_novelty_at_0_8
	summary_payload["global_generated_vs_train_novelty_at_0_9"] = global_generated_vs_train_novelty_at_0_9

	files_block = summary_payload.get("files")
	if not isinstance(files_block, dict):
		files_block = {}
	files_block["generated_samples_csv"] = str(generated_csv)
	files_block["protein_metrics_csv"] = str(protein_metrics_csv)
	summary_payload["files"] = files_block

	with summary_json_out.open("w", encoding="utf-8") as f:
		json.dump(summary_payload, f, indent=2, ensure_ascii=True)

	print(f"Saved protein metrics: {protein_metrics_csv}")
	print(f"Saved summary: {summary_json_out}")


if __name__ == "__main__":
	main()
