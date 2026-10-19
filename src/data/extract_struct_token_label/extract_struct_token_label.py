"""Precompute structural token labels for PRI30k.

The pipeline is cache-aware at every stage:
1. Encode all NTG graphs into graph embeddings and cache them.
2. Fit K-Means on train embeddings, predict labels for all embeddings, and cache both.
3. Attach ``rna_struct_token_labels`` to the PRI30k dataset and cache the new dataset.
4. If a cache file already exists, it is loaded directly instead of recomputing.
"""

from __future__ import annotations

import argparse
import importlib
import pickle
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import rootutils
import numpy as np
import torch
from sklearn.cluster import KMeans as SklearnKMeans
from lightning import seed_everything
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.gnn_module import NTGraphPretrainingLitModule

try:
   cp = importlib.import_module("cupy")
except ImportError:
   cp = None

try:
   CuMLKMeans = importlib.import_module("cuml.cluster").KMeans
except ImportError:
   CuMLKMeans = None


DEFAULT_NTG_DATASET_PATH = "path/to/data/processed/CoRPA/PRI30k/pretrain_gnn/ntg_dataset.pt"
DEFAULT_PRI30K_DATASET_PATH = "path/to/data/processed/CoRPA/PRI30k/train_lm/PRI30k_dataset.pt"


def _load_cache(path: str | Path) -> Any | None:
   path = Path(path)
   if not path.exists():
      return None
   return torch.load(path, mmap=True, weights_only=False)


def _save_cache(obj: Any, path: str | Path) -> None:
   path = Path(path)
   path.parent.mkdir(parents=True, exist_ok=True)
   torch.save(obj, path)


def _load_kmeans_model(path: str | Path) -> Any | None:
   path = Path(path)
   if not path.exists():
      return None
   try:
      with path.open("rb") as handle:
         return pickle.load(handle)
   except Exception:
      return None


def _save_kmeans_model(model: Any, path: str | Path) -> None:
   path = Path(path)
   path.parent.mkdir(parents=True, exist_ok=True)
   with path.open("wb") as handle:
      pickle.dump(model, handle)


def _normalize_split(split_data: Any) -> list[Any]:
   if split_data is None:
      return []
   if isinstance(split_data, list):
      return split_data
   if isinstance(split_data, dict):
      keys = list(split_data.keys())
      if not keys:
         return []
      length = len(split_data[keys[0]])
      return [{key: split_data[key][index] for key in keys} for index in range(length)]
   raise TypeError(f"Unsupported split data type: {type(split_data)}")


def _graph_key(graph: Data) -> str:
   belong_to = getattr(graph, "belong_to", None)
   if belong_to is None or str(belong_to).strip() == "":
      raise ValueError("Graph is missing 'belong_to'")
   token_index = getattr(graph, "token_index", None)
   if token_index is None:
      raise ValueError("Graph is missing 'token_index'")
   if isinstance(token_index, torch.Tensor):
      token_index = int(token_index.view(-1)[0].item())
   else:
      token_index = int(token_index)
   return f"{str(belong_to)}_{token_index}"


def _load_graph_encoder(checkpoint_path: str | Path, device: torch.device) -> NTGraphPretrainingLitModule:
   model = NTGraphPretrainingLitModule.load_from_checkpoint(
      str(checkpoint_path),
      map_location=device,
      strict=False,
   )
   model.eval()
   return model.to(device)


def _iter_graph_batches(graphs: list[Data], batch_size: int) -> Iterable[Batch]:
   loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
   return loader


def _build_graph_embeddings(
   graphs_by_split: dict[str, list[Data]],
   model: NTGraphPretrainingLitModule,
   device: torch.device,
   batch_size: int,
) -> dict[str, torch.Tensor]:
   embedding_dict: dict[str, torch.Tensor] = {}
   embedding_dict_train: dict[str, torch.Tensor] = {}
   with torch.no_grad():
      for split_name, graphs in graphs_by_split.items():
         if not graphs:
            continue
         for batch in tqdm(_iter_graph_batches(graphs, batch_size), desc=f"Encoding {split_name}"):
            keys = [_graph_key(graph) for graph in batch.to_data_list()]
            batch = batch.to(device)
            graph_emb = model(batch)["graph_emb"].detach().cpu()
            for key, emb in zip(keys, graph_emb, strict=True):
               if key in embedding_dict:
                  raise ValueError(f"Duplicate graph key detected: {key}")
               embedding_dict[key] = emb.contiguous()
               if split_name == "train":
                  embedding_dict_train[key] = emb.contiguous()
   return embedding_dict, embedding_dict_train


def _stack_train_embeddings(embeddings: dict[str, torch.Tensor], train_graphs: list[Data]) -> tuple[torch.Tensor, list[str]]:
   keys = [_graph_key(graph) for graph in train_graphs]
   missing = [key for key in keys if key not in embeddings]
   if missing:
      raise KeyError(f"Missing embeddings for train graphs: {missing[:5]}")
   stacked = torch.stack([embeddings[key].float() for key in keys], dim=0)
   return stacked, keys


def _to_numpy_features(features: torch.Tensor) -> np.ndarray:
   return features.detach().cpu().numpy()


def _to_cupy_features(features: torch.Tensor):
   if cp is None:
      raise RuntimeError("cuPy is required for the cuML backend")
   return cp.asarray(_to_numpy_features(features))


def _fit_kmeans(features: torch.Tensor, n_clusters: int, max_iter: int, tol: float, seed: int) -> Any:
   if features.ndim != 2:
      raise ValueError(f"Expected 2D features, got shape {tuple(features.shape)}")
   n_samples, _ = features.shape
   if n_samples < n_clusters:
      raise ValueError(f"Need at least {n_clusters} samples to fit K-Means, got {n_samples}")

   if CuMLKMeans is not None and cp is not None:
      try:
         model = CuMLKMeans(
            n_clusters=n_clusters,
            max_iter=max_iter,
            tol=tol,
            random_state=seed,
            n_init=1,
         )
         model.fit(_to_cupy_features(features))
         return model
      except Exception as exc:
         print(f"cuML KMeans failed, falling back to sklearn: {exc}")

   model = SklearnKMeans(
      n_clusters=n_clusters,
      max_iter=max_iter,
      tol=tol,
      random_state=seed,
      n_init=1,
   )
   model.fit(_to_numpy_features(features))
   return model


def _predict_labels(model: Any, features: torch.Tensor) -> np.ndarray:
   if CuMLKMeans is not None and isinstance(model, CuMLKMeans):
      labels = model.predict(_to_cupy_features(features))
      if cp is not None and isinstance(labels, cp.ndarray):
         return cp.asnumpy(labels)
      return np.asarray(labels)
   labels = model.predict(_to_numpy_features(features))
   return np.asarray(labels)


def _predict_struct_labels(
   embeddings: dict[str, torch.Tensor],
   kmeans_model: Any,
) -> dict[str, int]:
   keys = list(embeddings.keys())
   if not keys:
      return {}
   features = torch.stack([embeddings[key].float() for key in keys], dim=0)
   labels = _predict_labels(kmeans_model, features).tolist()
   return {key: int(label) for key, label in zip(keys, labels, strict=True)}


def _plot_tsne_cluster_scatter(
   split_name: str,
   graphs: list[Data],
   embeddings: dict[str, torch.Tensor],
   label_dict: dict[str, int],
   output_path: str | Path,
   seed: int,
) -> Path:
   try:
      from sklearn.decomposition import PCA
      from sklearn.manifold import TSNE
   except ImportError as exc:
      raise RuntimeError("t-SNE plotting requires scikit-learn") from exc

   output_path = Path(output_path)
   output_path.parent.mkdir(parents=True, exist_ok=True)

   feature_list: list[torch.Tensor] = []
   labels: list[int] = []
   for graph in graphs:
      key = _graph_key(graph)
      if key not in embeddings:
         raise KeyError(f"Missing embedding for graph: {key}")
      label = label_dict.get(key, -1)
      if label < 0:
         raise ValueError(f"Missing label for graph: {key}")
      feature_list.append(embeddings[key].float())
      labels.append(int(label))

   fig, ax = plt.subplots(figsize=(9, 7))
   if len(feature_list) < 2:
      ax.text(0.5, 0.5, "Not enough samples for t-SNE", ha="center", va="center", transform=ax.transAxes)
      ax.set_axis_off()
      fig.tight_layout()
      fig.savefig(output_path, dpi=200)
      plt.close(fig)
      return output_path

   features = torch.stack(feature_list, dim=0).numpy()
   if np.unique(labels).size < 2:
      ax.text(0.5, 0.5, "Only one cluster present", ha="center", va="center", transform=ax.transAxes)
      ax.set_axis_off()
      fig.tight_layout()
      fig.savefig(output_path, dpi=200)
      plt.close(fig)
      return output_path

   reduced = features
   if features.shape[1] > 2:
      pca_dims = min(50, features.shape[1], features.shape[0] - 1)
      if pca_dims >= 2:
         reduced = PCA(n_components=pca_dims, random_state=seed).fit_transform(features)

   perplexity = min(30.0, max(1.0, float(features.shape[0] - 1) / 3.0))
   if perplexity >= features.shape[0]:
      perplexity = max(1.0, float(features.shape[0] - 1))
   if perplexity >= features.shape[0]:
      perplexity = 1.0

   tsne = TSNE(
      n_components=2,
      perplexity=perplexity,
      init="pca",
      learning_rate="auto",
      random_state=seed,
   )
   embedding_2d = tsne.fit_transform(reduced)

   labels_array = np.asarray(labels, dtype=int)
   n_clusters = int(labels_array.max()) + 1
   scatter = ax.scatter(
      embedding_2d[:, 0],
      embedding_2d[:, 1],
      c=labels_array,
      cmap=plt.get_cmap("turbo", max(n_clusters, 1)),
      s=12,
      alpha=0.85,
      linewidths=0,
   )
   ax.set_title(f"{split_name} t-SNE cluster scatter")
   ax.set_xlabel("t-SNE dimension 1")
   ax.set_ylabel("t-SNE dimension 2")
   ax.grid(True, alpha=0.2)
   colorbar = fig.colorbar(scatter, ax=ax)
   colorbar.set_label("Cluster label")
   fig.tight_layout()
   fig.savefig(output_path, dpi=200)
   plt.close(fig)
   return output_path


def _resolve_split_graphs(graphs_by_split: dict[str, list[Data]], split_name: str, aliases: tuple[str, ...] = ()) -> list[Data]:
   for candidate in (split_name, *aliases):
      graphs = graphs_by_split.get(candidate)
      if graphs:
         return graphs
   return []


def _build_rna_struct_token_labels(record: dict[str, Any], label_dict: dict[str, int]) -> list[int]:
   rna_seq = str(record.get("rna_seq", ""))
   labels = [-1] * len(rna_seq)
   for token_index in range(len(rna_seq)):
      key = f"{record.get('belong_to', '')}_{token_index}"
      label = label_dict.get(key, -1)
      labels[token_index] = int(label)
   return labels


def _load_ntg_dataset(path: str | Path) -> dict[str, list[Data]]:
   raw = torch.load(path, mmap=True, weights_only=False)
   if not isinstance(raw, dict):
      raise TypeError("NTG dataset must be a dict of splits")
   graphs_by_split: dict[str, list[Data]] = {}
   for split_name, split_data in raw.items():
      graphs = _normalize_split(split_data)
      graphs_by_split[str(split_name)] = [graph for graph in graphs if isinstance(graph, Data)]
   return graphs_by_split


def _load_pri30k_dataset(path: str | Path) -> dict[str, list[dict[str, Any]]]:
   raw = torch.load(path, mmap=True, weights_only=False)
   if not isinstance(raw, dict):
      raise TypeError("PRI30k dataset must be a dict of splits")
   dataset: dict[str, list[dict[str, Any]]] = {}
   for split_name, split_data in raw.items():
      records = _normalize_split(split_data)
      dataset[str(split_name)] = [dict(record) for record in records]
   return dataset


def build_struct_token_labels(
   ntg_dataset_path: str | Path = DEFAULT_NTG_DATASET_PATH,
   pri30k_dataset_path: str | Path = DEFAULT_PRI30K_DATASET_PATH,
   checkpoint_path: str | Path | None = None,
   embedding_path: str | None = None,
   kmeans_path: str | None = None, 
   label_path: str | None = None,
   output_path: str | None = None,
   n_clusters: int = 64,
   batch_size: int = 32,
   max_iter: int = 100,
   tol: float = 1e-4,
   seed: int = 42,
   device: str = "cpu",
) -> dict[str, list[dict[str, Any]]]:
   device_obj = torch.device(device)
   seed_everything(seed, workers=True)

   print("Loading NTG dataset...")
   graphs_by_split = _load_ntg_dataset(ntg_dataset_path)
   print(f"Loaded NTG dataset with splits: {', '.join(graphs_by_split.keys())}")
   train_graphs = graphs_by_split.get("train", [])
   val_graphs = graphs_by_split.get("val", [])
   if not train_graphs:
      raise ValueError("NTG dataset does not contain a non-empty 'train' split")
   if not val_graphs:
      raise ValueError("NTG dataset does not contain a non-empty 'val' split")

   output_path = Path(output_path)
   plot_dir = output_path.parent
   train_plot_path = plot_dir / "ntg_struct_token_labels_train_tsne.png"
   val_plot_path = plot_dir / "ntg_struct_token_labels_val_tsne.png"

   print("Loading graph embeddings...")
   embeddings = _load_cache(embedding_path)
   if embeddings is None:
      print("Graph embeddings not found in cache, encoding graphs...")
      checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
      if checkpoint_path is None:
         raise ValueError("checkpoint_path is required to encode graphs")
      print(f"Loading graph encoder from checkpoint: {checkpoint_path}")
      model = _load_graph_encoder(checkpoint_path, device_obj)
      print(f"Graph encoder loaded. Device: {device_obj}, Model class: {model.__class__.__name__}")
      print("Encoding graphs to obtain embeddings...")
      embeddings, embedding_dict_train = _build_graph_embeddings(graphs_by_split, model=model, device=device_obj, batch_size=batch_size)
      print(f"Encoded {len(embeddings)} graph embeddings.")
      _save_cache(embeddings, embedding_path)
      _save_cache(embedding_dict_train, embedding_path.replace(".pt", "_train.pt"))
      print(f"Graph embeddings saved to cache: {embedding_path}")
   
   if output_path.exists() and train_plot_path.exists() and val_plot_path.exists():
      cached_dataset = torch.load(output_path, mmap=True, weights_only=False)
      if not isinstance(cached_dataset, dict):
         raise TypeError("Cached labeled PRI30k dataset must be a dict of splits")
      return cached_dataset

   kmeans_state = _load_kmeans_model(kmeans_path)
   label_dict = _load_cache(label_path)
   if kmeans_state is None or label_dict is None:
      train_features, _ = _stack_train_embeddings(embeddings, train_graphs)
      print(f"Fitting K-Means with n_clusters={n_clusters}, max_iter={max_iter}, tol={tol}, seed={seed}...")
      kmeans_state = _fit_kmeans(train_features, n_clusters=n_clusters, max_iter=max_iter, tol=tol, seed=seed)
      print("K-Means fitting completed.")
      print("Predicting structural token labels for all graphs...")
      label_dict = _predict_struct_labels(embeddings, kmeans_state)
      print(f"Predicted structural token labels for {len(label_dict)} graphs.")
      print(f"Saving KMeans model to: {kmeans_path}")
      _save_kmeans_model(kmeans_state, kmeans_path)
      print(f"Saving struct labels to: {label_path}")
      _save_cache(label_dict, label_path)
      print("K-Means model and struct labels saved to cache.")
   else:
      print(f"Loaded KMeans model from cache: {kmeans_path}")
      print(f"Loaded struct labels from cache: {label_path}")

   if output_path.exists():
      print(f"Loading labeled PRI30k dataset from cache: {output_path}")
      updated_dataset = torch.load(output_path, mmap=True, weights_only=False)
      if not isinstance(updated_dataset, dict):
         raise TypeError("Cached labeled PRI30k dataset must be a dict of splits")
   else:
      print("Attaching structural token labels to PRI30k dataset...")
      print(f"Loading PRI30k dataset from: {pri30k_dataset_path}")
      pri30k_dataset = _load_pri30k_dataset(pri30k_dataset_path)
      print(f"Loaded PRI30k dataset with splits: {', '.join(pri30k_dataset.keys())}")

      print("Building updated PRI30k dataset with structural token labels...")
      updated_dataset: dict[str, list[dict[str, Any]]] = {}
      for split_name, records in pri30k_dataset.items():
         updated_records: list[dict[str, Any]] = []
         for record in tqdm(records):
            new_record = dict(record)
            new_record["rna_struct_token_labels"] = _build_rna_struct_token_labels(new_record, label_dict)
            updated_records.append(new_record)
         updated_dataset[split_name] = updated_records

      print(f"Saving updated PRI30k dataset to: {output_path}")
      _save_cache(updated_dataset, output_path)
      print("Updated PRI30k dataset with structural token labels saved to cache.")

   if not train_plot_path.exists():
      print("Generating t-SNE cluster scatter plots...")
      _plot_tsne_cluster_scatter("train", train_graphs, embeddings, label_dict, train_plot_path, seed)
      print(f"Train t-SNE cluster scatter plot saved to: {train_plot_path}")
   if not val_plot_path.exists():
      print("Generating t-SNE cluster scatter plots...")
      _plot_tsne_cluster_scatter("val", val_graphs, embeddings, label_dict, val_plot_path, seed)
      print(f"Val t-SNE cluster scatter plot saved to: {val_plot_path}")

   return updated_dataset


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
   parser = argparse.ArgumentParser(description="Extract RNA structural token labels from an NTG checkpoint")
   parser.add_argument("--ntg-dataset-path", type=str, default=DEFAULT_NTG_DATASET_PATH)
   parser.add_argument("--pri30k-dataset-path", type=str, default=DEFAULT_PRI30K_DATASET_PATH)
   parser.add_argument("--checkpoint-path", type=str, required=True)
   parser.add_argument("--embedding-path", type=str, default=None)
   parser.add_argument("--kmeans-path", type=str, default=None)
   parser.add_argument("--label-path", type=str, default=None)
   parser.add_argument("--output-path", type=str, default=None)
   parser.add_argument("--n-clusters", type=int, default=64)
   parser.add_argument("--batch-size", type=int, default=32)
   parser.add_argument("--max-iter", type=int, default=100)
   parser.add_argument("--tol", type=float, default=1e-4)
   parser.add_argument("--seed", type=int, default=42)
   parser.add_argument("--device", type=str, default="cpu")
   return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
   args = _parse_args(argv)

   checkpoint_path = Path(args.checkpoint_path)
   checkpoint_dir = checkpoint_path.parent
   output_dir = checkpoint_dir / "extract_struct_token_labels" / f"seed{args.seed}"
   output_dir.mkdir(parents=True, exist_ok=True)
   kmeans_output_dir = output_dir / f"K{args.n_clusters}"
   kmeans_output_dir.mkdir(parents=True, exist_ok=True)

   args.embedding_path = str(checkpoint_dir / "ntg_graph_embeddings.pt") if args.embedding_path is None else args.embedding_path
   args.kmeans_path = str(kmeans_output_dir / f"ntg_struct_kmeans.pkl") if args.kmeans_path is None else args.kmeans_path
   args.label_path = str(kmeans_output_dir / f"ntg_struct_token_labels.pt") if args.label_path is None else args.label_path
   args.output_path = str(kmeans_output_dir / "PRI30k_dataset_with_struct_token_labels.pt") if args.output_path is None else args.output_path

   result = build_struct_token_labels(
      ntg_dataset_path=args.ntg_dataset_path,
      pri30k_dataset_path=args.pri30k_dataset_path,
      checkpoint_path=args.checkpoint_path,
      embedding_path=args.embedding_path,
      kmeans_path=args.kmeans_path,
      label_path=args.label_path,
      output_path=args.output_path,
      n_clusters=args.n_clusters,
      batch_size=args.batch_size,
      max_iter=args.max_iter,
      tol=args.tol,
      seed=args.seed,
      device=args.device,
   )
   for split_name, records in result.items():
      print(f"{split_name}: {len(records)} records")
   print(f"Saved labeled PRI30k dataset to {args.output_path}")


if __name__ == "__main__":
   main()
