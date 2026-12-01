#!/usr/bin/env python3
"""Build the Pseudomonas aeruginosa quantitative-affinity datasets.

The input is ``BindingDB_All_202609_tsv.zip`` (or its extracted TSV). Ki, Kd,
and IC50 are curated independently. Ligands are canonicalized with RDKit only;
no desalting, neutralization, or tautomer standardization is performed.

The UniProt canonical sequences used for the reported analysis were retrieved
through the UniProt REST API on 2026-09-23.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator

import pandas as pd
from rdkit import Chem, rdBase


SPECIES_NAME = "Pseudomonas aeruginosa"
ENDPOINT_COLUMNS = {"Ki": "Ki (nM)", "Kd": "Kd (nM)", "IC50": "IC50 (nM)"}
ORGANISM_COLUMN = "Target Source Organism According to Curator or DataSource"
CHAIN_COUNT_COLUMN = "Number of Protein Chains in Target (>1 implies a multichain complex)"
SEQUENCE_COLUMN = "BindingDB Target Chain Sequence 1"
SWISSPROT_COLUMN = "UniProt (SwissProt) Primary ID of Target Chain 1"
TREMBL_COLUMN = "UniProt (TrEMBL) Primary ID of Target Chain 1"
SMILES_COLUMN = "Ligand SMILES"
TARGET_NAME_COLUMN = "Target Name"
REACTANT_ID_COLUMN = "BindingDB Reactant_set_id"
MONOMER_ID_COLUMN = "BindingDB MonomerID"
INCHIKEY_COLUMN = "Ligand InChI Key"
SOURCE_COLUMN = "Curation/DataSource"
ARTICLE_DOI_COLUMN = "Article DOI"
ENTRY_DOI_COLUMN = "BindingDB Entry DOI"
PMID_COLUMN = "PMID"
CHEMBL_ID_COLUMN = "ChEMBL ID of Ligand"

PROVENANCE_COLUMNS = {
    REACTANT_ID_COLUMN: "BindingDB_Reactant_set_id",
    MONOMER_ID_COLUMN: "BindingDB_MonomerID",
    SOURCE_COLUMN: "source",
    ARTICLE_DOI_COLUMN: "article_doi",
    ENTRY_DOI_COLUMN: "bindingdb_entry_doi",
    PMID_COLUMN: "pmid",
    CHEMBL_ID_COLUMN: "chembl_ligand_id",
}

REQUIRED_COLUMNS = [
    ORGANISM_COLUMN,
    CHAIN_COUNT_COLUMN,
    SEQUENCE_COLUMN,
    SWISSPROT_COLUMN,
    TREMBL_COLUMN,
    SMILES_COLUMN,
    TARGET_NAME_COLUMN,
    REACTANT_ID_COLUMN,
    MONOMER_ID_COLUMN,
    INCHIKEY_COLUMN,
    SOURCE_COLUMN,
    ARTICLE_DOI_COLUMN,
    ENTRY_DOI_COLUMN,
    PMID_COLUMN,
    CHEMBL_ID_COLUMN,
    *ENDPOINT_COLUMNS.values(),
]

LEDGER_COLUMNS = [
    "measurement_uid",
    "source_row_number",
    "endpoint",
    "raw_measurement",
    "measurement_relation",
    "measurement_value_nm",
    "pAffinity",
    "exclusion_status",
    "uniprot_accession",
    "protein_sequence",
    "sequence_sha256",
    "original_smiles",
    "original_inchikey",
    "canonical_smiles",
    "target_name",
    *PROVENANCE_COLUMNS.values(),
]

MEASUREMENT_RE = re.compile(
    r"^\s*(?P<relation><=|>=|=|<|>|~|≈)?\s*"
    r"(?P<value>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)
TARGET_EXCLUSION_PATTERNS = [
    re.compile(r"\b(mutant|mutation|variant|engineered)\b", re.I),
    re.compile(r"\b(truncated|fragment|construct|partial)\b", re.I),
    re.compile(r"(?:\[|\(|\b(?:aa|residues?)\s*)\d+\s*[-–:]\s*\d+(?:\]|\))?", re.I),
    re.compile(r"(?:\[|\b)[A-Z]\d{1,5}[A-Z](?:\]|\b)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="BindingDB_All_202609_tsv.zip or TSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--uniprot-cache",
        type=Path,
        default=None,
        help="Optional UniProt validation cache used to resume interrupted queries.",
    )
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--uniprot-batch-size", type=int, default=80)
    parser.add_argument("--timeout", type=int, default=60)
    return parser.parse_args()


def normalize_sequence(value: str) -> str:
    return re.sub(r"[^A-Za-z]", "", value or "").upper()


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def parse_measurement(raw: str) -> tuple[str, float] | None:
    match = MEASUREMENT_RE.fullmatch(raw or "")
    if not match:
        return None
    relation = match.group("relation") or "="
    value = float(match.group("value"))
    if not math.isfinite(value) or value <= 0:
        return None
    return relation, value


def target_name_is_excluded(name: str) -> bool:
    return any(pattern.search(name or "") for pattern in TARGET_EXCLUSION_PATTERNS)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def join_unique(values: pd.Series) -> str:
    cleaned = {str(value).strip() for value in values if str(value).strip()}
    return ";".join(sorted(cleaned))


def measurement_uid(source_row_number: int, endpoint: str, reactant_id: str, raw: str) -> str:
    key = f"{source_row_number}\t{endpoint}\t{reactant_id}\t{raw}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@contextmanager
def open_tsv(path: Path) -> Iterator[IO[bytes]]:
    if path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(path)
        members = [name for name in archive.namelist() if name.lower().endswith((".tsv", ".txt"))]
        if len(members) != 1:
            archive.close()
            raise ValueError(f"Expected exactly one TSV/TXT file in {path}, found {len(members)}")
        handle = archive.open(members[0], "r")
        try:
            yield handle
        finally:
            handle.close()
            archive.close()
    else:
        with path.open("rb") as handle:
            yield handle


def load_uniprot_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["query_accession"]: row for row in csv.DictReader(handle, delimiter="\t")}


def save_uniprot_cache(path: Path, cache: dict[str, dict[str, str]]) -> None:
    fields = ["query_accession", "returned_accession", "organism_name", "taxonomy_id", "sequence", "status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for accession in sorted(cache):
            writer.writerow({field: cache[accession].get(field, "") for field in fields})


def fetch_uniprot_batch(accessions: list[str], timeout: int) -> dict[str, dict[str, str]]:
    query = " OR ".join(f"accession:{accession}" for accession in accessions)
    params = urllib.parse.urlencode(
        {
            "query": f"({query})",
            "format": "tsv",
            "fields": "accession,organism_name,organism_id,sequence",
            "size": max(100, len(accessions) * 2),
        }
    )
    request = urllib.request.Request(
        "https://rest.uniprot.org/uniprotkb/search?" + params,
        headers={"User-Agent": "BaCNet-BindingDB-curation/1.0"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response_text = response.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 4:
                raise RuntimeError(f"UniProt request failed after retries: {error}") from error
            time.sleep(2**attempt)

    found: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(response_text.splitlines(), delimiter="\t"):
        accession = row.get("Entry", "").strip()
        if accession:
            found[accession] = {
                "query_accession": accession,
                "returned_accession": accession,
                "organism_name": row.get("Organism", ""),
                "taxonomy_id": row.get("Organism (ID)", ""),
                "sequence": normalize_sequence(row.get("Sequence", "")),
                "status": "found",
            }
    return found


def validate_uniprot(
    accessions: set[str], cache_path: Path, batch_size: int, timeout: int
) -> dict[str, dict[str, str]]:
    cache = load_uniprot_cache(cache_path)
    missing = sorted(accessions.difference(cache))
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        found = fetch_uniprot_batch(batch, timeout)
        for accession in batch:
            cache[accession] = found.get(
                accession,
                {
                    "query_accession": accession,
                    "returned_accession": "",
                    "organism_name": "",
                    "taxonomy_id": "",
                    "sequence": "",
                    "status": "not_found",
                },
            )
        save_uniprot_cache(cache_path, cache)
    return cache


def read_candidates(
    input_path: Path, chunk_size: int
) -> tuple[list[dict[str, object]], list[dict[str, object]], Counter]:
    candidates: list[dict[str, object]] = []
    ledger: list[dict[str, object]] = []
    counts: Counter = Counter()
    source_row_offset = 0
    with open_tsv(input_path) as handle:
        chunks = pd.read_csv(
            handle,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            usecols=REQUIRED_COLUMNS,
            chunksize=chunk_size,
        )
        for chunk in chunks:
            counts["source_rows"] += len(chunk)
            chunk = chunk.copy()
            chunk["_source_row_number"] = range(
                source_row_offset + 2, source_row_offset + len(chunk) + 2
            )
            source_row_offset += len(chunk)
            chunk = chunk[chunk[ORGANISM_COLUMN].str.contains(SPECIES_NAME, case=False, regex=False)]
            counts["species_rows"] += len(chunk)
            for row in chunk.to_dict(orient="records"):
                accession = row[SWISSPROT_COLUMN].strip() or row[TREMBL_COLUMN].strip()
                sequence = normalize_sequence(row[SEQUENCE_COLUMN])
                canonical = canonicalize_smiles(row[SMILES_COLUMN])
                provenance = {
                    internal: str(row.get(source, "")).strip()
                    for source, internal in PROVENANCE_COLUMNS.items()
                }
                for endpoint, column in ENDPOINT_COLUMNS.items():
                    raw = row[column].strip()
                    if not raw:
                        continue
                    source_row_number = int(row["_source_row_number"])
                    uid = measurement_uid(
                        source_row_number,
                        endpoint,
                        provenance["BindingDB_Reactant_set_id"],
                        raw,
                    )
                    record: dict[str, object] = {
                        "measurement_uid": uid,
                        "source_row_number": source_row_number,
                        "endpoint": endpoint,
                        "raw_measurement": raw,
                        "measurement_relation": "",
                        "measurement_value_nm": "",
                        "pAffinity": "",
                        "exclusion_status": "pending_validation",
                        "uniprot_accession": accession,
                        "protein_sequence": sequence,
                        "sequence_sha256": sha256_text(sequence),
                        "original_smiles": row[SMILES_COLUMN],
                        "original_inchikey": row[INCHIKEY_COLUMN].strip(),
                        "canonical_smiles": canonical or "",
                        "target_name": row[TARGET_NAME_COLUMN],
                        **provenance,
                    }
                    if row[CHAIN_COUNT_COLUMN].strip() not in {"", "1"}:
                        record["exclusion_status"] = "excluded_multichain"
                    elif target_name_is_excluded(row[TARGET_NAME_COLUMN]):
                        record["exclusion_status"] = "excluded_target_name"
                    elif not accession or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{4,19}", accession):
                        record["exclusion_status"] = "excluded_missing_uniprot"
                    elif not sequence:
                        record["exclusion_status"] = "excluded_missing_sequence"
                    elif canonical is None:
                        record["exclusion_status"] = "excluded_invalid_smiles"
                    measurement = parse_measurement(raw)
                    if record["exclusion_status"] == "pending_validation":
                        if measurement is None:
                            record["exclusion_status"] = "excluded_invalid_measurement"
                        else:
                            relation, value_nm = measurement
                            record["measurement_relation"] = relation
                            record["measurement_value_nm"] = value_nm
                            record["pAffinity"] = 9.0 - math.log10(value_nm)
                            if relation != "=":
                                record["exclusion_status"] = "excluded_non_exact_measurement"
                    ledger.append(record)
                    status = str(record["exclusion_status"])
                    if status != "pending_validation":
                        counts[status] += 1
                        continue
                    candidates.append(dict(record))
    counts["measurement_rows_with_endpoint"] = len(ledger)
    return candidates, ledger, counts


def curate_candidates(
    candidates: list[dict[str, object]],
    uniprot_cache: dict[str, dict[str, str]],
    counts: Counter,
    ledger: list[dict[str, object]] | None = None,
) -> pd.DataFrame:
    retained: list[dict[str, object]] = []
    final_status: dict[str, str] = {}
    for row in candidates:
        record = uniprot_cache.get(str(row["uniprot_accession"]), {})
        canonical_sequence = normalize_sequence(record.get("sequence", ""))
        if record.get("status") != "found" or not canonical_sequence:
            counts["excluded_uniprot_not_found"] += 1
            final_status[str(row.get("measurement_uid", ""))] = "excluded_uniprot_not_found"
            continue
        if row["protein_sequence"] != canonical_sequence:
            counts["excluded_sequence_mismatch"] += 1
            final_status[str(row.get("measurement_uid", ""))] = "excluded_sequence_mismatch"
            continue
        if len(canonical_sequence) > 1022:
            counts["excluded_sequence_too_long"] += 1
            final_status[str(row.get("measurement_uid", ""))] = "excluded_sequence_too_long"
            continue
        row = dict(row)
        row["protein_sequence"] = canonical_sequence
        row["sequence_sha256"] = sha256_text(canonical_sequence)
        final_status[str(row.get("measurement_uid", ""))] = "retained_for_aggregation"
        retained.append(row)

    if ledger is not None:
        for row in ledger:
            uid = str(row.get("measurement_uid", ""))
            if uid in final_status:
                row["exclusion_status"] = final_status[uid]
                if final_status[uid] == "retained_for_aggregation":
                    row["sequence_sha256"] = sha256_text(str(row.get("protein_sequence", "")))

    if not retained:
        return pd.DataFrame()
    frame = pd.DataFrame(retained)
    provenance_defaults = [
        "measurement_uid",
        "source_row_number",
        "sequence_sha256",
        *PROVENANCE_COLUMNS.values(),
    ]
    for column in provenance_defaults:
        if column not in frame:
            frame[column] = ""
    keys = ["endpoint", "uniprot_accession", "canonical_smiles"]
    aggregated = (
        frame.groupby(keys, as_index=False)
        .agg(
            pAffinity=("pAffinity", "median"),
            protein_sequence=("protein_sequence", "first"),
            target_name=("target_name", "first"),
            duplicate_measurement_count=("pAffinity", "size"),
            sequence_sha256=("sequence_sha256", "first"),
            source_row_ids=("source_row_number", join_unique),
            measurement_uids=("measurement_uid", join_unique),
            BindingDB_Reactant_set_id=("BindingDB_Reactant_set_id", join_unique),
            BindingDB_MonomerID=("BindingDB_MonomerID", join_unique),
            curation_data_sources=("source", join_unique),
            article_dois=("article_doi", join_unique),
            bindingdb_entry_dois=("bindingdb_entry_doi", join_unique),
            pmids=("pmid", join_unique),
            chembl_ligand_ids=("chembl_ligand_id", join_unique),
        )
        .sort_values(keys)
    )
    aggregated["measurement_value_nm"] = 10.0 ** (9.0 - aggregated["pAffinity"])
    counts["retained_measurements"] = len(frame)
    counts["aggregated_pairs"] = len(aggregated)
    return aggregated


def summarize_ledger(ledger: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for endpoint in ENDPOINT_COLUMNS:
        rows = [row for row in ledger if row.get("endpoint") == endpoint]
        statuses = Counter(str(row.get("exclusion_status", "")) for row in rows)
        summary[endpoint] = {
            "measurement_rows": len(rows),
            "retained_measurements": statuses.get("retained_for_aggregation", 0),
            **{key: value for key, value in sorted(statuses.items()) if key},
        }
    return summary


def attach_compound_ids(
    curated: pd.DataFrame, ledger: list[dict[str, object]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign content-derived compound IDs and return the original-key mapping."""
    mapping_columns = [
        "original_inchikey",
        "original_smiles",
        "standardized_id",
        "standardized_smiles",
        "standardization_method",
    ]
    if curated.empty:
        return curated, pd.DataFrame(columns=mapping_columns)

    canonical_values = sorted(curated["canonical_smiles"].dropna().astype(str).unique())
    compound_ids = {
        smiles: f"BDBCANON-{sha256_text(smiles)[:16]}" for smiles in canonical_values
    }
    curated = curated.copy()
    curated["compound_id"] = curated["canonical_smiles"].map(compound_ids)
    curated["protein_sequence_id"] = curated["sequence_sha256"]
    curated["pair_id"] = (
        curated["protein_sequence_id"].astype(str) + "::" + curated["compound_id"].astype(str)
    )

    rows = []
    for row in ledger:
        if row.get("exclusion_status") != "retained_for_aggregation":
            continue
        canonical = str(row.get("canonical_smiles", ""))
        rows.append(
            {
                "original_inchikey": str(row.get("original_inchikey", "")),
                "original_smiles": str(row.get("original_smiles", "")),
                "standardized_id": compound_ids.get(canonical, ""),
                "standardized_smiles": canonical,
                "standardization_method": "RDKit isomeric canonical SMILES only",
            }
        )
    mapping = pd.DataFrame(rows, columns=mapping_columns).drop_duplicates(
        ["original_inchikey", "original_smiles"]
    )
    return curated, mapping.sort_values(
        ["standardized_id", "original_inchikey", "original_smiles"]
    ).reset_index(drop=True)


def build_manifest(
    args: argparse.Namespace,
    counts: Counter,
    ledger: list[dict[str, object]],
    outputs: list[Path],
    cache_path: Path,
) -> dict[str, object]:
    return {
        "input": {
            "path": str(args.input),
            "sha256": sha256_file(args.input),
        },
        "uniprot_cache": {
            "path": str(cache_path),
            "sha256": sha256_file(cache_path) if cache_path.exists() else "",
        },
        "settings": {
            "species_name": SPECIES_NAME,
            "endpoints": list(ENDPOINT_COLUMNS),
            "chunk_size": args.chunk_size,
            "uniprot_batch_size": args.uniprot_batch_size,
            "timeout_seconds": args.timeout,
            "uniprot_cache": str(cache_path),
            "uniprot_rest_endpoint": "https://rest.uniprot.org/uniprotkb/search",
            "maximum_protein_length": 1022,
            "measurement_relation_retained": "=",
            "compound_standardization": "RDKit isomeric canonical SMILES only",
        },
        "processing_order": [
            "organism selection",
            "endpoint detection",
            "single-chain and target-name eligibility",
            "UniProt accession and BindingDB sequence availability",
            "RDKit isomeric canonical SMILES generation",
            "positive exact measurement selection and pAffinity conversion",
            "UniProt canonical-sequence exact matching",
            "protein-length restriction",
            "within-endpoint median aggregation",
        ],
        "provenance_columns": {
            internal: source for source, internal in PROVENANCE_COLUMNS.items()
        },
        "counts": dict(sorted(counts.items())),
        "endpoint_counts": summarize_ledger(ledger),
        "outputs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in outputs
        ],
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "rdkit": rdBase.rdkitVersion,
        },
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.uniprot_cache or args.output_dir / "uniprot_validation_cache.tsv"
    candidates, ledger, counts = read_candidates(args.input, args.chunk_size)
    accessions = {str(row["uniprot_accession"]) for row in candidates}
    cache = validate_uniprot(accessions, cache_path, args.uniprot_batch_size, args.timeout)
    curated = curate_candidates(candidates, cache, counts, ledger)
    curated, compound_mapping = attach_compound_ids(curated, ledger)
    output_paths: list[Path] = []
    for endpoint in ENDPOINT_COLUMNS:
        output = args.output_dir / f"pseudomonas_aeruginosa_{endpoint.lower()}.csv"
        if curated.empty:
            pd.DataFrame().to_csv(output, index=False)
        else:
            curated[curated["endpoint"] == endpoint].to_csv(output, index=False)
        output_paths.append(output)
        print(f"Wrote {output}")
    ledger_path = args.output_dir / "bindingdb_measurement_ledger.csv.gz"
    pd.DataFrame(ledger, columns=LEDGER_COLUMNS).to_csv(
        ledger_path, index=False, compression="gzip"
    )
    output_paths.append(ledger_path)
    mapping_path = args.output_dir / "bindingdb_compound_mapping.csv"
    compound_mapping.to_csv(mapping_path, index=False)
    output_paths.append(mapping_path)
    counts["ledger_rows"] = len(ledger)
    counts["mapped_original_compounds"] = len(compound_mapping)
    manifest_path = args.output_dir / "bindingdb_preparation_manifest.json"
    manifest = build_manifest(args, counts, ledger, output_paths, cache_path)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {ledger_path}")
    print(f"Wrote {mapping_path}")
    print(f"Wrote {manifest_path}")
    for key in sorted(counts):
        print(f"{key}: {counts[key]}")


if __name__ == "__main__":
    main()
