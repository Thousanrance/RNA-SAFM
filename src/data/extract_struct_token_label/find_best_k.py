"""通过 Elbow Method 和 Calinski-Harabasz 指数寻找最佳的聚类 K 值。

脚本流程：
1. 读入所有 RNA NTGraph 的 graph embedding。
2. 对 K = 64..256（步长 64）分别做 KMeans 聚类。
3. 计算每个 K 的 inertia（Elbow Method）和 Calinski-Harabasz 指数。
4. 绘制折线图并保存。
5. 输出 CH 指数最大的 K。
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import calinski_harabasz_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
   cp = importlib.import_module("cupy")
except ImportError:
   cp = None

try:
   CuMLKMeans = importlib.import_module("cuml.cluster").KMeans
except ImportError:
   CuMLKMeans = None


DEFAULT_EMBEDDING_PATH = "path/to/logs/gnn_train/runs/timestamp/checkpoints/ntg_graph_embeddings_train.pt"


def _load_cache(path: str | Path) -> Any:
   return torch.load(Path(path), mmap=True, weights_only=False)


def _normalize_embeddings(raw: Any) -> dict[str, torch.Tensor]:
   if isinstance(raw, dict):
      if not raw:
         return {}
      if all(isinstance(value, torch.Tensor) for value in raw.values()):
         return {str(key): value.detach().cpu() for key, value in raw.items()}

      flattened: dict[str, torch.Tensor] = {}

      def collect(prefix: str, value: Any) -> None:
         if isinstance(value, torch.Tensor):
            flattened[prefix] = value.detach().cpu()
            return
         if isinstance(value, dict):
            for child_key, child_value in value.items():
               next_prefix = f"{prefix}/{child_key}" if prefix else str(child_key)
               collect(next_prefix, child_value)
            return
         if isinstance(value, (list, tuple)):
            for index, child_value in enumerate(value):
               next_prefix = f"{prefix}/{index}" if prefix else str(index)
               collect(next_prefix, child_value)

      for key, value in raw.items():
         collect(str(key), value)

      if flattened:
         return flattened
   raise TypeError("Embedding cache must be a dict or a nested structure containing tensors")


def _build_feature_matrix(embeddings: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
   if not embeddings:
      raise ValueError("No embeddings found in the cache")
   keys = sorted(embeddings)
   features = []
   for key in keys:
      tensor = embeddings[key].detach().float().reshape(-1)
      features.append(tensor)
   matrix = torch.stack(features, dim=0).contiguous()
   return matrix, keys


def _to_numpy(features: torch.Tensor) -> np.ndarray:
   return features.detach().cpu().numpy()


def _to_cupy(features: torch.Tensor):
   if cp is None:
      raise RuntimeError("cuPy is required for the cuML backend")
   return cp.asarray(_to_numpy(features))


def _fit_kmeans(features: torch.Tensor, k: int, seed: int, max_iter: int, tol: float, n_init: int):
   if CuMLKMeans is not None and cp is not None:
      try:
         print(f"Trying cuML KMeans for K={k}...")
         estimator = CuMLKMeans(
            n_clusters=k,
            random_state=seed,
            max_iter=max_iter,
            tol=tol,
            n_init=n_init,
         )
         gpu_features = _to_cupy(features)
         labels = estimator.fit_predict(gpu_features)
         return estimator, labels, True
      except Exception as exc:
         print(f"cuML KMeans failed for K={k}, falling back to sklearn: {exc}")

   print(f"Using sklearn KMeans for K={k}...")
   estimator = SklearnKMeans(
      n_clusters=k,
      random_state=seed,
      max_iter=max_iter,
      tol=tol,
      n_init=n_init,
   )
   cpu_features = _to_numpy(features)
   labels = estimator.fit_predict(cpu_features)
   return estimator, labels, False


def _to_label_array(labels: Any) -> np.ndarray:
   if cp is not None and isinstance(labels, cp.ndarray):
      return cp.asnumpy(labels)
   return np.asarray(labels)


def _sweep_kmeans(
   features: torch.Tensor,
   k_values: list[int],
   seed: int,
   max_iter: int,
   tol: float,
   n_init: int,
) -> list[tuple[int, float, float]]:
   n_samples = features.shape[0]
   cpu_features = _to_numpy(features)
   results: list[tuple[int, float, float]] = []
   for k in k_values:
      if k >= n_samples:
         print(f"Skip K={k}: n_samples={n_samples} is too small")
         continue

      print(f"Running KMeans for K={k}...")
      try:
         estimator, labels, _ = _fit_kmeans(features, k, seed, max_iter, tol, n_init)
         labels_np = _to_label_array(labels)
         unique_labels = np.unique(labels_np)
         if unique_labels.size < 2:
            print(f"Skip K={k}: only one cluster produced")
            continue
         print(f"Calculating inertias for K={k}...")
         inertia = float(getattr(estimator, "inertia_", float("nan")))
         print(f"Calculating Calinski-Harabasz score for K={k}...")
         ch_score = float(calinski_harabasz_score(cpu_features, labels_np))
         results.append((k, inertia, ch_score))
         print(f"K={k}: inertia={inertia:.6f}, calinski_harabasz={ch_score:.6f}")
      except Exception as exc:
         print(f"K={k}: failed ({exc.__class__.__name__}: {exc})")
   return results


def _plot_scores(
   scores: list[tuple[int, float, float]],
   output_path: str | Path,
   k_start: int,
   k_end: int,
   k_step: int,
) -> None:
   output_path = Path(output_path)
   output_path.parent.mkdir(parents=True, exist_ok=True)

   fig, (ax_inertia, ax_ch) = plt.subplots(2, 1, figsize=(9.5, 9.0), sharex=True)
   if not scores:
      ax_inertia.text(0.5, 0.5, "No valid KMeans results", ha="center", va="center", transform=ax_inertia.transAxes)
      ax_inertia.set_axis_off()
      ax_ch.set_axis_off()
   else:
      ks = [item[0] for item in scores]
      inertias = [item[1] for item in scores]
      ch_scores = [item[2] for item in scores]
      best_k, best_score = max(((item[0], item[2]) for item in scores), key=lambda item: item[1])

      ax_inertia.plot(ks, inertias, marker="o", linewidth=2.0, color="#1f77b4")
      ax_inertia.set_ylabel("Inertia")
      ax_inertia.set_title("Elbow Method")
      ax_inertia.grid(True, alpha=0.25)

      ax_ch.plot(ks, ch_scores, marker="o", linewidth=2.0, color="#2ca02c")
      ax_ch.scatter([best_k], [best_score], color="#d62728", s=70, zorder=3, label=f"best K={best_k}")
      ax_ch.annotate(
         f"best={best_score:.4f}",
         xy=(best_k, best_score),
         xytext=(8, 8),
         textcoords="offset points",
         fontsize=10,
         color="#d62728",
      )
      ax_ch.legend(frameon=False)
      ax_ch.set_ylabel("Calinski-Harabasz")
      ax_ch.set_title("Calinski-Harabasz Index")
      ax_ch.grid(True, alpha=0.25)

   ax_ch.set_xlabel("K")
   if scores:
      ax_ch.set_xticks([item[0] for item in scores])
   fig.suptitle(f"KMeans diagnostics from {k_start} to {k_end} step {k_step}", y=0.98)

   fig.tight_layout()
   fig.savefig(output_path, dpi=200)
   print(f"KMeans diagnostic plot saved to: {output_path}")
   plt.close(fig)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
   parser = argparse.ArgumentParser(description="Find the best K with Elbow Method and Calinski-Harabasz Score")
   parser.add_argument("--embedding-path", type=str, default=DEFAULT_EMBEDDING_PATH)
   # parser.add_argument("--output-path", type=str, default=None)
   parser.add_argument("--k-start", type=int, default=64)
   parser.add_argument("--k-end", type=int, default=256)
   parser.add_argument("--k-step", type=int, default=64)
   parser.add_argument("--seed", type=int, default=42)
   parser.add_argument("--max-iter", type=int, default=100)
   parser.add_argument("--tol", type=float, default=1e-4)
   parser.add_argument("--n-init", type=int, default=1)
   return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
   args = _parse_args(argv)

   print(f"Loading embeddings from: {args.embedding_path}")
   raw_embeddings = _load_cache(args.embedding_path)
   print(f"Loaded {len(raw_embeddings)} embeddings.")
   embeddings = _normalize_embeddings(raw_embeddings)
   features, _ = _build_feature_matrix(embeddings)

   k_values = list(range(args.k_start, args.k_end + 1, args.k_step))
   k_values.insert(0, 32)
   print(f"Sweeping KMeans for K in {k_values}...")

   scores = _sweep_kmeans(
      features=features,
      k_values=k_values,
      seed=args.seed,
      max_iter=args.max_iter,
      tol=args.tol,
      n_init=args.n_init,
   )

   if not scores:
      raise RuntimeError("No valid K values produced a diagnostic score")

   output_dir = Path(args.embedding_path).parent / "extract_struct_token_labels" / f"seed{args.seed}" / "find_best_k"
   output_dir.mkdir(parents=True, exist_ok=True)

   output_path = output_dir / f"kmeans_diagnostics_from{args.k_start}to{args.k_end}step{args.k_step}.png"

   _plot_scores(scores, output_path, args.k_start, args.k_end, args.k_step)

   best_k, best_score = max(((item[0], item[2]) for item in scores), key=lambda item: item[1])
   print(f"Best K by Calinski-Harabasz: {best_k}")
   print(f"Best Calinski-Harabasz Score: {best_score:.6f}")


if __name__ == "__main__":
   main()