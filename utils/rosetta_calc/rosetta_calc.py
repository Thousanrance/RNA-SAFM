"""Batch interface analysis for PRI30k protein-RNA complexes with Rosetta.
This script reads the PRI30k split CSV, resolves each CIF in PDBs/, converts the
selected protein/RNA chains into a temporary PDB, runs Rosetta InterfaceAnalyzer,
and appends one output row per complex to a CSV as soon as the calculation
finishes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import logging
import math
import os
import re
import subprocess
import sys
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

try:
        import gemmi
except ImportError as exc:  # pragma: no cover - dependency error is environment specific
        raise ImportError("gemmi not found: pip install gemmi") from exc

ROSETTA_SCRIPTS_BIN = "path/to/rosetta.source.release-371/main/source/bin/rosetta_scripts.linuxgccrelease"
DEFAULT_INPUT_DIR = Path("path/to/CoRPA/PRI30k")
DEFAULT_INPUT_CSV = DEFAULT_INPUT_DIR / "splits" / "pretrain_length_750_clean.csv"
DEFAULT_OUTPUT_CSV = DEFAULT_INPUT_DIR / "rosetta_analysis_smoke" / "pri30k_rosetta_interface_analysis.csv"
DEFAULT_BEST_MODEL_DIR = DEFAULT_INPUT_DIR / "rosetta_analysis_smoke" / "relax"
DEFAULT_LOG_FILE = Path(__file__).resolve().with_name("rosetta_calc.log")
DEFAULT_WORK_DIR = Path(__file__).resolve().with_name("rosetta_calc_work")

PDB_CHAIN_IDS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

METRIC_COLUMNS = [
        "total_score",
        "complex_normalized",
        "dG_cross",
        "dG_cross/dSASAx100",
        "dG_separated",
        "dG_separated/dSASAx100",
        "dSASA_hphobic",
        "dSASA_int",
        "dSASA_polar",
        "delta_unsatHbonds",
        "dslf_fa13",
        "fa_atr",
        "fa_dun",
        "fa_elec",
        "fa_intra_rep",
        "fa_intra_sol_xover4",
        "fa_rep",
        "fa_sol",
        "hbond_E_fraction",
        "hbond_bb_sc",
        "hbond_lr_bb",
        "hbond_sc",
        "hbond_sr_bb",
        "hbonds_int",
        "lk_ball_wtd",
        "nres_all",
        "nres_int",
        "omega",
        "p_aa_pp",
        "packstat",
        "per_residue_energy_int",
        "pro_close",
        "rama_prepro",
        "ref",
        "sc_value",
        "side1_normalized",
        "side1_score",
        "side2_normalized",
        "side2_score",
        "yhh_planarity",
]


def setup_logging(log_file: Path) -> None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s | %(levelname)s | %(message)s",
                handlers=[
                        logging.StreamHandler(sys.stdout),
                        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
                ],
                force=True,
        )


def sanitize_fragment(value: object) -> str:
        return re.sub(r"\s+", "", str(value).strip())


def split_chain_list(value: object) -> List[str]:
        text = str(value).strip()
        if not text:
                return []
        parts = re.split(r"[\s,;/]+", text)
        return [part for part in (piece.strip() for piece in parts) if part]


def normalized_chain_group(value: object) -> str:
        return sanitize_fragment(value)


def is_pdb_chain_id_compatible(chain_id: str) -> bool:
        return len(chain_id) == 1 and chain_id in PDB_CHAIN_IDS


def read_complex_structure(cif_path: Path) -> gemmi.Structure:
        if cif_path.suffix.lower() == ".cif":
                with cif_path.open("r", encoding="utf-8-sig", errors="ignore") as handle:
                        content = handle.read()
                start = content.lower().find("data_")
                if start != -1:
                        content = content[start:]
                else:
                        content = "data_rosetta\n" + content.lstrip()
                cif_doc = gemmi.cif.read_string(content)
                return gemmi.make_structure_from_block(cif_doc[-1])
        return gemmi.read_structure(str(cif_path))


def allocate_pdb_chain_ids(count: int) -> List[str]:
        if count > len(PDB_CHAIN_IDS):
                raise ValueError(f"Too many chains for PDB format: {count} > {len(PDB_CHAIN_IDS)}")
        return PDB_CHAIN_IDS[:count]


def choose_output_chain_names(protein_chain: str, rna_chain: str) -> Tuple[str, str]:
        if (
                is_pdb_chain_id_compatible(protein_chain)
                and is_pdb_chain_id_compatible(rna_chain)
                and protein_chain != rna_chain
        ):
                return protein_chain, rna_chain
        return "A", "B"


def build_selected_structure(cif_path: Path, chain_ids: Sequence[str], output_chain_names: Sequence[str]) -> Tuple[gemmi.Structure, Dict[str, str]]:
        structure = read_complex_structure(cif_path)

        structure.remove_waters()

        selected = gemmi.Structure()
        selected.add_model(gemmi.Model("1"))

        wanted = [chain_id for chain_id in chain_ids if chain_id]
        if not wanted:
                raise ValueError(f"No useful ID: {cif_path}")

        if len(output_chain_names) != len(wanted):
                raise ValueError(f"Output chain name count mismatch: wanted={wanted}, output={list(output_chain_names)}")

        chain_map = dict(zip(wanted, output_chain_names))

        added = 0
        for model in structure:
                for chain in model:
                        chain_name = chain.name.strip()
                        if chain_name in chain_map:
                                chain.name = chain_map[chain_name]
                                selected[0].add_chain(chain)
                                added += 1

        if added == 0:
                raise ValueError(f"Not found specified Chain ID in CIF: {cif_path}; chain_ids={wanted}")

        return selected, chain_map


def resolve_complex_path(pdb_dir: Path, pdb_id: str, protein_chains: object, rna_chains: object) -> Path:
        protein_fragment = sanitize_fragment(protein_chains)
        rna_fragment = sanitize_fragment(rna_chains)
        candidate = pdb_dir / f"{pdb_id}_{protein_fragment}_{rna_fragment}.cif"
        if candidate.exists():
                return candidate

        alternate = pdb_dir / f"{pdb_id}_{protein_fragment}_{rna_fragment}.mmcif"
        if alternate.exists():
                return alternate

        raise FileNotFoundError(
                f"Not found CIF: pdb={pdb_id}, protein_chains={protein_chains}, rna_chains={rna_chains}"
        )


def generate_rosetta_xml(xml_path: Path, protein_group: str, rna_group: str) -> None:
        xml_content = f"""<ROSETTASCRIPTS>
        <SCOREFXNS>
                <ScoreFunction name="ref15" weights="ref2015" />
        </SCOREFXNS>
        <MOVERS>
                <FastRelax name="relax" scorefxn="ref15" repeats="1" />
                <InterfaceAnalyzerMover name="iam" scorefxn="ref15" interface="{protein_group}_{rna_group}" pack_input="0" pack_separated="1" />
        </MOVERS>
        <PROTOCOLS>
                <Add mover="relax" />
                <Add mover="iam" />
        </PROTOCOLS>
        <OUTPUT scorefxn="ref15" />
</ROSETTASCRIPTS>
"""
        xml_path.write_text(xml_content, encoding="utf-8")


@lru_cache(maxsize=1)
def get_rosetta_env() -> Dict[str, str]:
        env = os.environ.copy()
        rosetta_source_dir = Path(ROSETTA_SCRIPTS_BIN).resolve().parents[1]
        build_dir = rosetta_source_dir / "build"

        lib_dirs: List[str] = []
        if build_dir.exists():
                for root, _dirs, files in os.walk(build_dir):
                        if any(file_name.endswith(".so") for file_name in files):
                                lib_dirs.append(root)

        if lib_dirs:
                existing = env.get("LD_LIBRARY_PATH", "")
                merged = ":".join(lib_dirs)
                env["LD_LIBRARY_PATH"] = f"{merged}:{existing}" if existing else merged

        return env


def parse_scorefile(score_path: Path) -> Dict[str, float]:
        headers: Optional[List[str]] = None
        row: Optional[List[str]] = None

        with score_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                        if not line.startswith("SCORE:"):
                                continue
                        tokens = line.split()
                        if len(tokens) < 3:
                                continue
                        if "description" in tokens:
                                headers = tokens[1:]
                        else:
                                row = tokens[1:]

        if not headers or not row or len(headers) != len(row):
                raise RuntimeError(f"Rosetta scorefile parsing failed: {score_path}")

        score_dict = dict(zip(headers, row))
        metrics: Dict[str, float] = {}
        for column in METRIC_COLUMNS:
                raw_value = score_dict.get(column)
                if raw_value is None:
                        metrics[column] = math.nan
                        continue
                try:
                        metrics[column] = float(raw_value)
                except ValueError:
                        metrics[column] = math.nan

        return metrics


def run_rosetta_interface_analyzer(
        complex_pdb: Path,
        protein_group: str,
        rna_group: str,
        work_dir: Path,
) -> Dict[str, float]:
        xml_name = "interface_analyzer.xml"
        score_name = "interface_analyzer.sc"
        xml_path = work_dir / xml_name
        score_path = work_dir / score_name
        stdout_path = work_dir / "rosetta.stdout.log"
        stderr_path = work_dir / "rosetta.stderr.log"

        generate_rosetta_xml(xml_path, protein_group, rna_group)

        command = [
                ROSETTA_SCRIPTS_BIN,
                "-s",
                str(complex_pdb),
                "-parser:protocol",
                str(xml_path),
                "-ignore_unrecognized_res",
                "1",
                "-relax:constrain_relax_to_start_coords",
                "1",
                "-out:file:scorefile",
                str(score_path),
                "-out:prefix",
                "rosetta_out_",
                "-out:no_nstruct_label",
                "-nstruct",
                "1",
                "-overwrite",
                "1",
        ]

        result = subprocess.run(
                command,
                cwd=str(work_dir),
                env=get_rosetta_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
        )
        stdout_path.write_text(result.stdout or "", encoding="utf-8")
        stderr_path.write_text(result.stderr or "", encoding="utf-8")
        stdout_tail = (result.stdout or "")[-2000:]
        stderr_tail = (result.stderr or "")[-2000:]
        if result.returncode != 0:
                raise RuntimeError(
                        f"Rosetta running failed (returncode={result.returncode}): stdout_tail={stdout_tail!r} stderr_tail={stderr_tail!r} | stdout={stdout_path} stderr={stderr_path}"
                )

        if not score_path.exists():
                available_sc_files = sorted(p.name for p in work_dir.glob("*.sc"))
                raise RuntimeError(
                        f"Can not output Rosetta scorefile: {score_path} | work_dir_sc_files={available_sc_files} | stdout_tail={stdout_tail!r} stderr_tail={stderr_tail!r} | binary={ROSETTA_SCRIPTS_BIN}"
                )

        return parse_scorefile(score_path)


def find_relaxed_output_pdb(work_dir: Path, input_pdb: Path) -> Path:
        input_name = input_pdb.name
        expected_path = work_dir / f"rosetta_out_{input_name}"
        if expected_path.exists():
                return expected_path
        else:
                return input_pdb

def evaluate_record(
        row: Mapping[str, str],
        pdb_dir: Path,
        metric_columns: Sequence[str],
        work_dir:Path,
        best_model_dir: Path,
) -> Tuple[Tuple[str, ...], Dict[str, object]]:
        pdb_id = str(row.get("PDB", "")).strip()
        protein_chains = str(row.get("Protein chains", "")).strip()
        rna_chains = str(row.get("RNA chains", "")).strip()
        chain_ids = split_chain_list(protein_chains) + split_chain_list(rna_chains)
        record_key = (
                str(row.get("index", "")),
                pdb_id,
                protein_chains,
                rna_chains,
        )

        row_output: Dict[str, object] = dict(row)
        for column in metric_columns:
                row_output[column] = math.nan

        complex_path = resolve_complex_path(pdb_dir, pdb_id, protein_chains, rna_chains)
        protein_chain_list = split_chain_list(protein_chains)
        rna_chain_list = split_chain_list(rna_chains)
        all_chain_list = protein_chain_list + rna_chain_list
        protein_output_chain, rna_output_chain = choose_output_chain_names(
                protein_chain_list[0],
                rna_chain_list[0],
        )

        work_dir.mkdir(parents=True, exist_ok=True)
        best_model_dir.mkdir(parents=True, exist_ok=True)
        run_dir_name = f"{pdb_id}_{normalized_chain_group(protein_chains)}_{normalized_chain_group(rna_chains)}"
        run_dir = work_dir / run_dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        selected_pdb = run_dir / f"{run_dir_name}.pdb"
        selected_structure, chain_map = build_selected_structure(
                complex_path,
                all_chain_list,
                [protein_output_chain, rna_output_chain],
        )
        selected_structure.write_pdb(str(selected_pdb))

        protein_temp_group = "".join(chain_map[chain_id] for chain_id in protein_chain_list)
        rna_temp_group = "".join(chain_map[chain_id] for chain_id in rna_chain_list)

        metrics = run_rosetta_interface_analyzer(
                complex_pdb=selected_pdb,
                protein_group=protein_temp_group,
                rna_group=rna_temp_group,
                work_dir=run_dir,
        )

        relaxed_pdb = find_relaxed_output_pdb(run_dir, selected_pdb)
        best_model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(relaxed_pdb, best_model_dir / relaxed_pdb.name)

        row_output.update(metrics)
        return record_key, row_output


def load_processed_keys(output_csv: Path) -> set[Tuple[str, ...]]:
        processed: set[Tuple[str, ...]] = set()
        if not output_csv.exists():
                return processed

        with output_csv.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                        processed.add(
                                (
                                        str(row.get("index", "")),
                                        str(row.get("PDB", "")),
                                        str(row.get("Protein chains", "")),
                                        str(row.get("RNA chains", "")),
                                )
                        )
        return processed


def ensure_output_file(output_csv: Path, fieldnames: Sequence[str], overwrite: bool) -> None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and output_csv.exists():
                output_csv.unlink()

        if output_csv.exists():
                with output_csv.open("r", newline="", encoding="utf-8") as handle:
                        reader = csv.reader(handle)
                        existing_header = next(reader, None)
                if existing_header is not None and list(existing_header) != list(fieldnames):
                        raise ValueError(f"Output CSV table head differs from current settings: {output_csv}")
                return

        with output_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()


def iter_input_rows(input_csv: Path) -> Iterator[Dict[str, str]]:
        with input_csv.open("r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                        yield row


def process_batch(
        input_csv: Path,
        pdb_dir: Path,
        output_csv: Path,
        work_dir: Path,
        best_model_dir: Path,
        max_workers: int,
        overwrite: bool,
        resume: bool,
        row_start: int = 0,
        row_end: Optional[int] = None,
        limit: Optional[int] = None,
) -> None:
        with input_csv.open("r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                input_fieldnames = list(reader.fieldnames or [])

        fieldnames = input_fieldnames + [column for column in METRIC_COLUMNS if column not in input_fieldnames]
        ensure_output_file(output_csv, fieldnames, overwrite=overwrite)

        processed_keys = load_processed_keys(output_csv) if resume and output_csv.exists() else set()
        if processed_keys:
                logging.info("Detected existing output, skipped %d processed items", len(processed_keys))

        rows_iter = iter_input_rows(input_csv)
        row_index = 0

        def next_pending_row() -> Optional[Dict[str, str]]:
                nonlocal limit, row_index
                for row in rows_iter:
                        current_index = row_index
                        row_index += 1
                        if current_index < row_start:
                                continue
                        if row_end is not None and current_index >= row_end:
                                return None
                        if limit is not None and limit <= 0:
                                return None
                        record_key = (
                                str(row.get("index", "")),
                                str(row.get("PDB", "")),
                                str(row.get("Protein chains", "")),
                                str(row.get("RNA chains", "")),
                        )
                        if record_key in processed_keys:
                                continue
                        if limit is not None:
                                limit -= 1
                        return row
                return None

        with output_csv.open("a", newline="", encoding="utf-8") as out_handle:
                writer = csv.DictWriter(out_handle, fieldnames=fieldnames)

                in_flight: Dict[concurrent.futures.Future[Tuple[Tuple[str, ...], Dict[str, object]]], Dict[str, str]] = {}
                completed = 0
                submitted = 0

                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

                        def submit_next() -> bool:
                                nonlocal submitted
                                row = next_pending_row()
                                if row is None:
                                        return False
                                future = executor.submit(evaluate_record, row, pdb_dir, METRIC_COLUMNS, work_dir, best_model_dir)
                                in_flight[future] = row
                                submitted += 1
                                return True

                        for _ in range(max_workers):
                                if not submit_next():
                                        break

                        while in_flight:
                                done, _pending = concurrent.futures.wait(
                                        in_flight.keys(),
                                        return_when=concurrent.futures.FIRST_COMPLETED,
                                )
                                for future in done:
                                        row = in_flight.pop(future)
                                        record_key = (
                                                str(row.get("index", "")),
                                                str(row.get("PDB", "")),
                                                str(row.get("Protein chains", "")),
                                                str(row.get("RNA chains", "")),
                                        )
                                        try:
                                                _key, row_output = future.result()
                                                processed_keys.add(record_key)
                                        except Exception as exc:
                                                logging.warning(
                                                        "The caculation failed and the metrics have been set to NaN: index=%s PDB=%s chains=%s/%s | %s",
                                                        row.get("index", ""),
                                                        row.get("PDB", ""),
                                                        row.get("Protein chains", ""),
                                                        row.get("RNA chains", ""),
                                                        exc,
                                                )
                                                row_output = dict(row)
                                                for column in METRIC_COLUMNS:
                                                        row_output[column] = math.nan

                                        writer.writerow({field: row_output.get(field, "") for field in fieldnames})
                                        out_handle.flush()
                                        completed += 1

                                        if completed % 50 == 0:
                                                logging.info("Completed %d items, submitted %d items", completed, submitted)

                                        while len(in_flight) < max_workers:
                                                if not submit_next():
                                                        break

                logging.info("Batch analysis is complete. %d records have been written.", completed)


def parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Run Rosetta InterfaceAnalyzer on all PRI30k CIF complexes.")
        parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV, help="PRI30k split CSV path")
        parser.add_argument("--pdb-dir", type=Path, default=DEFAULT_INPUT_DIR / "PDBs", help="Directory containing CIF files")
        parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path")
        parser.add_argument("--best-model-dir", type=Path, default=DEFAULT_BEST_MODEL_DIR, help="Directory to save relaxed best_model.pdb files")
        parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE, help="Log file path")
        parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Temporary work directory used for Rosetta runs")
        parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="Number of worker threads")
        parser.add_argument("--overwrite", action="store_true", help="Overwrite the output CSV if it already exists")
        parser.add_argument("--no-resume", action="store_true", help="Do not skip rows that already exist in the output CSV")
        parser.add_argument("--row-start", type=int, default=0, help="0-based start row index in the input CSV")
        parser.add_argument("--row-end", type=int, default=None, help="0-based exclusive end row index in the input CSV")
        parser.add_argument("--limit", type=int, default=None, help="Process at most N new rows")
        return parser.parse_args()


def main() -> None:
        args = parse_args()
        setup_logging(args.log_file)
        csv.field_size_limit(sys.maxsize)

        if not args.input_csv.exists():
                raise FileNotFoundError(f"Not found CSV: {args.input_csv}")
        if not args.pdb_dir.exists():
                raise FileNotFoundError(f"Not found CIF dir: {args.pdb_dir}")

        logging.info("Input CSV: %s", args.input_csv)
        logging.info("CIF dir: %s", args.pdb_dir)
        logging.info("Output CSV: %s", args.output_csv)
        logging.info("Log file: %s", args.log_file)
        logging.info("Work dir: %s", args.work_dir)
        logging.info("Number of threads: %d", args.workers)

        process_batch(
                input_csv=args.input_csv,
                pdb_dir=args.pdb_dir,
                output_csv=args.output_csv,
                work_dir=args.work_dir,
                best_model_dir=args.best_model_dir,
                max_workers=args.workers,
                overwrite=args.overwrite,
                resume=not args.no_resume,
                row_start=args.row_start,
                row_end=args.row_end,
                limit=args.limit,
        )


if __name__ == "__main__":
        main()