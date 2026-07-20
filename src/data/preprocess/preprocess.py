from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import gemmi
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data
from tqdm import tqdm

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

RNA_VALID_LETTERS = {"A", "C", "G", "U"}
RNA_BASE_ATOM = {"A": "N9", "G": "N9", "C": "N1", "U": "N1"}
DEFAULT_BOX_CUTOFF = 8.0
DEFAULT_EDGE_CUTOFF = 4.0
DEFAULT_MAX_NEIGHBORS = 5
PROTEIN_ENTITY_ID = 0
RNA_ENTITY_ID = 1
DEFAULT_CIF_DIR = "path/to/data/raw/CoRPA/PRI30k/rosetta_analysis_rm_waters/relax/CIF"
DEFAULT_CSV_PATH = "path/to/data/raw/CoRPA/PRI30k/rosetta_analysis_rm_waters/calc_res_merged/pri30k_rosetta_interface_analysis_merged_no_nan_no_extreme_outlier.csv"
DEFAULT_DATASET_OUTPUT_PATH = "path/to/data/processed/CoRPA/PRI30k/train_lm/PRI30k_dataset.pt"
DEFAULT_NTG_OUTPUT_PATH = "path/to/data/processed/CoRPA/PRI30k/pretrain_gnn/ntg_dataset.pt"

@dataclass(frozen=True)
class AtomRecord:
	atom_type_id: int
	pos: np.ndarray
	entity: str
	entity_id: int
	token_index: int
	atom_name: str
	residue_name: str
	residue_seq_id: int


@dataclass(frozen=True)
class ResidueSpec:
	token_index: int
	seq_char: str
	residue_name: str
	residue_seq_id: int
	anchor_positions: list[np.ndarray]
	

def _clean_text(value: Any) -> str:
	if value is None:
		return ""
	if isinstance(value, float) and np.isnan(value):
		return ""
	return str(value).strip()


def _extract_protein_sequence(sequence: str) -> str:
	return sequence.split(":")[-1].strip() if ":" in sequence else sequence


def _normalize_id(value: Any) -> str:
	text = _clean_text(value)
	if text.endswith(".0") and text[:-2].isdigit():
		return text[:-2]
	return text


def _load_split_table(csv_path: Path) -> pd.DataFrame:
	frame = pd.read_csv(csv_path, dtype=str).fillna("")
	unnamed_columns = [column for column in frame.columns if column.startswith("Unnamed")]
	if unnamed_columns:
		frame = frame.drop(columns=unnamed_columns)
	return frame


def _find_chain(model: gemmi.Model, chain_id: str) -> gemmi.Chain:
	for chain in model:
		if chain.name == chain_id:
			return chain
	raise KeyError(f"Chain '{chain_id}' not found in structure")


def _residue_letter(residue: gemmi.Residue) -> str | None:
	residue_info = gemmi.find_tabulated_residue(residue.name.strip())
	if residue_info is None or residue_info.kind != gemmi.ResidueKind.RNA:
		return None
	letter = residue_info.one_letter_code.strip().upper()
	if letter not in RNA_VALID_LETTERS:
		return None
	return letter


def _atom_position(atom: gemmi.Atom) -> np.ndarray:
	return np.asarray([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32)


def _residue_anchor_positions(residue: gemmi.Residue) -> ResidueSpec:
	letter = _residue_letter(residue)
	seq_char = letter if letter is not None else "N"
	residue_name = residue.name.strip()
	residue_seq_id = int(residue.seqid.num)

	anchor_positions: list[np.ndarray] = []
	c4_atom = _select_atom(residue, "C4'")
	if c4_atom is None:
		return ResidueSpec(
			token_index=-1,
			seq_char=seq_char,
			residue_name=residue_name,
			residue_seq_id=residue_seq_id,
			anchor_positions=anchor_positions,
		)

	anchor_positions.append(_atom_position(c4_atom))
	if letter is not None:
		for atom_name in ("P", RNA_BASE_ATOM[letter]):
			atom = _select_atom(residue, atom_name)
			if atom is not None:
				anchor_positions.append(_atom_position(atom))
	else:
		for atom_name in ("P", "N9", "N1"):
			atom = _select_atom(residue, atom_name)
			if atom is not None:
				anchor_positions.append(_atom_position(atom))
				if atom_name in {"N9", "N1"}:
					break

	return ResidueSpec(
		token_index=-1,
		seq_char=seq_char,
		residue_name=residue_name,
		residue_seq_id=residue_seq_id,
		anchor_positions=anchor_positions,
	)


def _select_atom(residue: gemmi.Residue, atom_name: str) -> gemmi.Atom | None:
	best_atom = None
	best_score = (-1.0, -1)
	for atom in residue:
		if atom.name.strip() != atom_name:
			continue
		altloc = atom.altloc
		altloc_score = 1 if altloc in ("", "\x00", "A") else 0
		score = (float(atom.occ), altloc_score)
		if score > best_score:
			best_atom = atom
			best_score = score
	return best_atom


def _atom_type_id(atom: gemmi.Atom) -> int:
	atomic_number = int(atom.element.atomic_number)
	return atomic_number if atomic_number > 0 else 0


def _atom_record(
	atom: gemmi.Atom,
	chain_id: str,
	entity_id: int,
	token_index: int,
	residue_name: str,
	residue_seq_id: int,
) -> AtomRecord:
	return AtomRecord(
		atom_type_id=_atom_type_id(atom),
		pos=np.asarray([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32),
		entity=chain_id,
		entity_id=entity_id,
		token_index=token_index,
		atom_name=atom.name.strip(),
		residue_name=residue_name,
		residue_seq_id=residue_seq_id,
	)


def _edge_type(source_entity: int, target_entity: int) -> int:
	if source_entity == PROTEIN_ENTITY_ID and target_entity == PROTEIN_ENTITY_ID:
		return 0
	if source_entity == RNA_ENTITY_ID and target_entity == RNA_ENTITY_ID:
		return 1
	return 2


def _collect_complex_atoms(protein_chain: gemmi.Chain, rna_chain: gemmi.Chain) -> list[AtomRecord]:
	combined_atoms: list[AtomRecord] = []
	for residue in protein_chain:
		residue_seq_id = int(residue.seqid.num)
		residue_name = residue.name.strip()
		for atom in residue:
			combined_atoms.append(
				_atom_record(
					atom,
					chain_id=protein_chain.name,
					entity_id=PROTEIN_ENTITY_ID,
					token_index=-1,
					residue_name=residue_name,
					residue_seq_id=residue_seq_id,
				)
			)

	for token_index, residue in enumerate(rna_chain):
		residue_seq_id = int(residue.seqid.num)
		residue_name = residue.name.strip()
		for atom in residue:
			combined_atoms.append(
				_atom_record(
					atom,
					chain_id=rna_chain.name,
					entity_id=RNA_ENTITY_ID,
					token_index=token_index,
					residue_name=residue_name,
					residue_seq_id=residue_seq_id,
				)
			)

	return combined_atoms


def _build_struct_tokens(
	records: list[AtomRecord],
	center_token_index: int,
	center_seq_char: str,
	residue_name: str,
	residue_seq_id: int,
	belong_to: str,
	edge_cutoff: float,
	max_neighbors: int,
) -> Data:
	if not records:
		raise ValueError("No atoms were selected for the graph")

	x = torch.tensor([record.atom_type_id for record in records], dtype=torch.long)
	pos_np = np.stack([record.pos for record in records], axis=0)
	pos = torch.tensor(pos_np, dtype=torch.float32)
	entity_id = torch.tensor([record.entity_id for record in records], dtype=torch.long)
	atom_name = [record.atom_name for record in records]
	entity = [record.entity for record in records]
	residue_name_list = [record.residue_name for record in records]
	residue_seq_id_tensor = torch.tensor([record.residue_seq_id for record in records], dtype=torch.long)

	tree = cKDTree(pos_np)
	edge_sources: list[int] = []
	edge_targets: list[int] = []
	edge_types: list[int] = []
	for source_index, source_pos in enumerate(pos_np):
		neighbor_indices = tree.query_ball_point(source_pos, r=edge_cutoff)
		neighbor_indices = [int(index) for index in neighbor_indices if int(index) != source_index]
		if not neighbor_indices:
			continue
		neighbor_distances = sorted(
			(
				int(target_index),
				float(np.linalg.norm(source_pos - pos_np[int(target_index)])),
			)
			for target_index in neighbor_indices
		)
		for target_index, _ in sorted(neighbor_distances, key=lambda item: (item[1], item[0]))[:max_neighbors]:
			edge_sources.append(source_index)
			edge_targets.append(target_index)
			edge_types.append(_edge_type(int(entity_id[source_index]), int(entity_id[target_index])))

	if edge_sources:
		edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
		edge_attr = torch.tensor(edge_types, dtype=torch.long).view(-1, 1)
	else:
		edge_index = torch.empty((2, 0), dtype=torch.long)
		edge_attr = torch.empty((0, 1), dtype=torch.long)

	return Data(
		x=x,
		pos=pos,
		entity=entity_id,
		token_index=torch.tensor(center_token_index, dtype=torch.long),
		base_type=center_seq_char,
		is_binding_site=torch.tensor(int(any(record.entity_id == PROTEIN_ENTITY_ID for record in records)), dtype=torch.long),
		belong_to=belong_to,
		edge_index=edge_index,
		edge_attr=edge_attr,
		atom_name=atom_name,
		residue_name=residue_name_list,
		residue_seq_id=residue_seq_id_tensor,
	)


def build_rna_struct_tokens(
	cif_path: Path,
	protein_chain_id: str,
	rna_chain_id: str,
	box_cutoff: float = DEFAULT_BOX_CUTOFF,
	edge_cutoff: float = DEFAULT_EDGE_CUTOFF,
	max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
) -> tuple[str, list[Data]]:
	structure = gemmi.read_structure(str(cif_path))
	if len(structure) == 0:
		raise ValueError(f"Structure '{cif_path}' does not contain any model")

	model = structure[0]
	protein_chain = _find_chain(model, protein_chain_id)
	rna_chain = _find_chain(model, rna_chain_id)
	combined_atoms = _collect_complex_atoms(protein_chain, rna_chain)
	if not combined_atoms:
		return "", []

	positions = np.stack([record.pos for record in combined_atoms], axis=0)
	tree = cKDTree(positions)
	belong_to = cif_path.stem
	rna_seq: list[str] = []
	graphs: list[Data] = []

	for token_index, residue in enumerate(rna_chain):
		spec = _residue_anchor_positions(residue)
		spec = ResidueSpec(
			token_index=token_index,
			seq_char=spec.seq_char,
			residue_name=spec.residue_name,
			residue_seq_id=spec.residue_seq_id,
			anchor_positions=spec.anchor_positions,
		)
		rna_seq.append(spec.seq_char)
		if not spec.anchor_positions:
			continue

		selected_indices: set[int] = set()
		for center_position in spec.anchor_positions:
			for atom_index in tree.query_ball_point(center_position, r=box_cutoff):
				selected_indices.add(int(atom_index))

		records = [combined_atoms[index] for index in sorted(selected_indices)]
		graph = _build_struct_tokens(
			records=records,
			center_token_index=token_index,
			center_seq_char=spec.seq_char,
			residue_name=spec.residue_name,
			residue_seq_id=spec.residue_seq_id,
			belong_to=belong_to,
			edge_cutoff=edge_cutoff,
			max_neighbors=max_neighbors,
		)
		graphs.append(graph)

	return "".join(rna_seq), graphs


def _record_from_row(
	row: pd.Series,
	cif_root: Path,
	box_cutoff: float,
	edge_cutoff: float,
	max_neighbors: int,
	strict: bool = False,
) -> dict[str, Any] | None:
	index = row.get("index", row.get("Unnamed: 0", ""))
	pdb_id = _normalize_id(row["PDB"])
	protein_chain_id = _clean_text(row["Protein chains"])
	rna_chain_id = _clean_text(row["RNA chains"])
	protein_seq = _extract_protein_sequence(_clean_text(row["Protein sequences"]))
	uniprot_id = _clean_text(row["UniProt ID"])
	binding_score = row.get("dG_separated", None)
	if binding_score != "":
		binding_score = pd.to_numeric(binding_score, errors="coerce")
		if pd.isna(binding_score):
			binding_score = None
	else:
		binding_score = None

	cif_path = cif_root / f"{pdb_id}_{protein_chain_id}_{rna_chain_id}.cif"
	if not cif_path.exists():
		if strict:
			raise FileNotFoundError(f"Missing CIF file: {cif_path}")
		return None

	try:
		rna_seq, graphs = build_rna_struct_tokens(
			cif_path=cif_path,
			protein_chain_id=protein_chain_id,
			rna_chain_id=rna_chain_id,
			box_cutoff=box_cutoff,
			edge_cutoff=edge_cutoff,
			max_neighbors=max_neighbors,
		)
	except Exception as exc:
		if strict:
			raise
		print(f"[skip] {pdb_id} {protein_chain_id} {rna_chain_id}: {exc}")
		return None

	return {
		"index": int(index) if str(index).strip() != "" else index,
		"PDB": pdb_id,
		"protein_chain_id": protein_chain_id,
		"rna_chain_id": rna_chain_id,
		"protein_seq": protein_seq,
		"Uniprot ID": uniprot_id,
		"rna_seq": rna_seq,
		"rna_struct_tokens": graphs, 
		"rna_binding_site": [int(graph.token_index) for graph in graphs if int(graph.is_binding_site) == 1],
		"belong_to": cif_path.stem,
		"binding_score": binding_score,
	}


def build_pri30k_dataset(
	cif_dir: str | Path = "/data0/xiaozhenran/project/RBP_RNADesign_3D/data/raw/CoRPA/PRI30k/rosetta_analysis_rm_waters/relax/CIF",
	csv_path: str = "/data0/xiaozhenran/project/RBP_RNADesign_3D/data/raw/CoRPA/PRI30k/rosetta_analysis_rm_waters/calc_res_merged/pri30k_rosetta_interface_analysis_merged_no_nan_no_extreme_outlier.csv",
	box_cutoff: float = DEFAULT_BOX_CUTOFF,
	edge_cutoff: float = DEFAULT_EDGE_CUTOFF,
	max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
	strict: bool = False,
	limit: int | None = None,
	exclude_graphs: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[Data]]]:
	cif_root = Path(cif_dir)
	csv_path = Path(csv_path)

	frame = _load_split_table(csv_path)
	dataset: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
	ntg_dataset: dict[str, list[Data]] = {"train": [], "val": []}

	for index, row in tqdm(frame.iterrows(), total=len(frame), desc="Processing records"):
		split = _clean_text(row.get("fold_0", "")).lower()
		if split not in dataset:
			continue

		record = _record_from_row(
			row,
			cif_root=cif_root,
			box_cutoff=box_cutoff,
			edge_cutoff=edge_cutoff,
			max_neighbors=max_neighbors,
			strict=strict,
		)
		if record is not None:
			dataset[split].append(record)
			ntg_dataset[split].extend(record["rna_struct_tokens"])
		
		if exclude_graphs and record is not None:
			record["rna_struct_tokens"] = None  # Clear graph objects to save memory
		
		if limit is not None and index >= limit:
			print(f"Reached limit of {limit} for debug, stopping early")
			break

	print('Finished building dataset with the following splits:')
	for split, records in dataset.items():
		print(f'  {split}: {len(records)} records')

	print('Finished building ntg_dataset with the following splits:')
	for split, graphs in ntg_dataset.items():
		print(f'  {split}: {len(graphs)} graphs')

	return dataset, ntg_dataset


def save_dataset(dataset: dict[str, list[dict[str, Any]]], output_path: str | Path) -> None:
	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)

	if output_path.suffix.lower() in {".pt", ".pth"}:
		torch.save(dataset, output_path)
		return

	with output_path.open("wb") as handle:
		pickle.dump(dataset, handle)


def unit_test(
	index: int,
	cif_dir: str = DEFAULT_CIF_DIR,
	csv_path: str = DEFAULT_CSV_PATH,
	box_cutoff: float = DEFAULT_BOX_CUTOFF,
	edge_cutoff: float = DEFAULT_EDGE_CUTOFF,
	max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
) -> dict[str, Any]:
	# 单条记录调试入口：给一个 CSV 行号，打印元数据和图对象的核心张量信息。
	cif_root = Path(cif_dir)
	csv_path = Path(csv_path)

	frame = _load_split_table(csv_path)
	if index < 0 or index >= len(frame):
		raise IndexError(f"index {index} is out of range for CSV with {len(frame)} rows")

	row = frame.iloc[index]
	record = _record_from_row(
		row,
		cif_root=cif_root,
		box_cutoff=box_cutoff,
		edge_cutoff=edge_cutoff,
		max_neighbors=max_neighbors,
		strict=True,
		exclude_graphs=False,
	)
	if record is None:
		raise RuntimeError(f"Failed to process row at index {index}")

	print("index:", record["index"])
	print("PDB:", record["PDB"])
	print("protein_chain_id:", record["protein_chain_id"])
	print("rna_chain_id:", record["rna_chain_id"])
	print("protein_seq:", record["protein_seq"])
	print("Uniprot ID:", record["Uniprot ID"])
	print("rna_seq:", record["rna_seq"])
	print("rna_seq length:", len(record["rna_seq"]))
	print("rna_binding_site:", record["rna_binding_site"])
	graphs = record["rna_struct_tokens"]
	print("rna_struct_tokens count:", len(graphs))
	if graphs:
		graph = graphs[len(graphs) // 2]  # 打印中间一个图的核心信息
		print("rna_struct_tokens[0].x shape:", graph.x.shape)
		print("rna_struct_tokens[0].pos shape:", graph.pos.shape)
		print("rna_struct_tokens[0].edge_index shape:", graph.edge_index.shape)
		print("rna_struct_tokens[0].edge_attr shape:", graph.edge_attr.shape)
		print("rna_struct_tokens[0].entity:", graph.entity)
		print("rna_struct_tokens[0].token_index:", graph.token_index)
		print("rna_struct_tokens[0].base_type:", graph.base_type)
		print("rna_struct_tokens[0].is_binding_site:", graph.is_binding_site)
		print("rna_struct_tokens[0].belong_to:", graph.belong_to)
	return record


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Build PRI30k PyG contact-map dataset")
	parser.add_argument(
		"--cif-dir",
		type=str,
		default=DEFAULT_CIF_DIR,
		help="Directory of CIF raw files",
	)
	parser.add_argument(
		"--csv-path",
		type=str,
		default=DEFAULT_CSV_PATH,
		help="Path to the split CSV file",
	)
	parser.add_argument(
		"--output",
		type=str,
		default=DEFAULT_DATASET_OUTPUT_PATH,
		help="Output .pt or .pkl file",
	)
	parser.add_argument(
		"--cutoff",
		"--box-cutoff",
		dest="box_cutoff",
		type=float,
		default=DEFAULT_BOX_CUTOFF,
		help="Distance cutoff in angstroms for the anchor box",
	)
	parser.add_argument(
		"--edge-cutoff",
		type=float,
		default=DEFAULT_EDGE_CUTOFF,
		help="Distance cutoff in angstroms for edges",
	)
	parser.add_argument(
		"--max-neighbors",
		type=int,
		default=DEFAULT_MAX_NEIGHBORS,
		help="Maximum neighbors kept per atom",
	)
	parser.add_argument(
		"--ntg-output",
		type=str,
		default=DEFAULT_NTG_OUTPUT_PATH,
		help="Output path for the train/val ntg_dataset",
	)
	parser.add_argument(
		"--strict",
		action="store_true",
		help="Raise on the first parsing error instead of skipping records",
	)
	parser.add_argument(
		"--exclude-graphs",
		action="store_true",
		help="Exclude graph objects from the dataset records",
	)
	parser.add_argument(
		"--limit",
		type=int,
		default=None,
		help="Limit the number of records to process (for debugging)",
	)
	parser.add_argument(
		"--unit-test-index",
		type=int,
		default=None,
		help="Run unit_test on the specified CSV row index and print the extracted metadata",
	)
	return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
	args = _parse_args(argv)
	if args.unit_test_index is not None:
		unit_test(
			index=args.unit_test_index,
			cif_dir=args.cif_dir,
			csv_path=args.csv_path,
			box_cutoff=args.box_cutoff,
			edge_cutoff=args.edge_cutoff,
			max_neighbors=args.max_neighbors,
		)
		return
	dataset, ntg_dataset = build_pri30k_dataset(
		cif_dir=args.cif_dir,
		csv_path=args.csv_path,
		box_cutoff=args.box_cutoff,
		edge_cutoff=args.edge_cutoff,
		max_neighbors=args.max_neighbors,
		strict=args.strict,
		limit=args.limit,
		exclude_graphs=args.exclude_graphs,
	)
	save_dataset(dataset, args.output)
	save_dataset(ntg_dataset, args.ntg_output)
	print(
		f"Saved PRI30k dataset to {args.output} with train={len(dataset['train'])} and val={len(dataset['val'])}"
	)
	print(
		f"Saved ntg dataset to {args.ntg_output} with train={len(ntg_dataset['train'])} and val={len(ntg_dataset['val'])}"
	)


if __name__ == "__main__":
	main()