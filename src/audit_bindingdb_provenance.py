#!/usr/bin/env python3
"""Trace BindingDB measurement provenance into a final CPI analysis table.

The command links a CPI-level analysis table to the retained measurement
ledger used to construct its observed affinities.  Compound identifiers are
reconstructed from the same standardization mapping used by the analysis.
It then reports whether each CPI is supported only by the requested source,
by that source together with other sources, by other sources only, or cannot
be traced.

No database files are distributed with BaCNet.  Supply locally obtained
BindingDB-derived files and write outputs to an ignored ``outputs`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


ANALYSIS_KEY = ["endpoint", "protein_sequence_id", "compound_id"]
EXCLUDED_STATUS = "excluded_exact_pair_in_S"
RETAINED_STATUSES = {"retained_for_aggregation", "retained_no_exact_pair_in_S"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-input",
        type=Path,
        required=True,
        help="Final CPI-level CSV/CSV.GZ after the STITCH-pair exclusion.",
    )
    parser.add_argument(
        "--measurement-ledger",
        type=Path,
        required=True,
        help="Measurement-level exclusion ledger containing source and exclusion_status.",
    )
    parser.add_argument(
        "--compound-mapping",
        type=Path,
        required=True,
        help="CSV mapping original_inchikey/original_smiles to standardized_id.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source",
        default="ChEMBL",
        help="Exact Curation/DataSource label to trace (default: ChEMBL).",
    )
    parser.add_argument(
        "--exclude-endpoint",
        default="Ki",
        help="Endpoint used for the optional UniProt-exclusion sensitivity set.",
    )
    parser.add_argument(
        "--exclude-uniprot",
        action="append",
        default=[],
        help="UniProt accession to exclude in an additional sensitivity set; repeatable.",
    )
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return token or "source"


def join_unique(values: pd.Series) -> str:
    return ";".join(sorted(set(values.dropna().astype(str))))


def map_ledger_compounds(ledger: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Attach standardized compound IDs using exact keys then a safe InChIKey fallback."""
    required_mapping = ["original_inchikey", "original_smiles", "standardized_id"]
    require_columns(mapping, required_mapping, "compound mapping")
    require_columns(ledger, required_mapping[:2], "measurement ledger")
    if mapping.duplicated(required_mapping[:2]).any():
        raise ValueError("Compound mapping has duplicate original_inchikey/original_smiles keys")

    merged = ledger.merge(
        mapping[required_mapping],
        on=required_mapping[:2],
        how="left",
        validate="many_to_one",
    )
    merged["mapping_method"] = "unmapped"
    merged.loc[merged["standardized_id"].notna(), "mapping_method"] = "exact_original_key"

    by_inchikey = (
        mapping.groupby("original_inchikey", as_index=False)
        .agg(
            standardized_id_fallback=("standardized_id", "first"),
            n_standardized_ids=("standardized_id", "nunique"),
        )
    )
    merged = merged.merge(by_inchikey, on="original_inchikey", how="left", validate="many_to_one")
    fallback = merged["standardized_id"].isna() & merged["n_standardized_ids"].eq(1)
    merged.loc[fallback, "standardized_id"] = merged.loc[
        fallback, "standardized_id_fallback"
    ]
    merged.loc[fallback, "mapping_method"] = "unique_inchikey_fallback"
    return merged.drop(columns=["standardized_id_fallback", "n_standardized_ids"])


def normalize_endpoint(values: pd.Series) -> pd.Series:
    normalized = values.astype(str).str.strip().str.upper()
    return normalized.map({"IC50": "IC50", "KD": "Kd", "KI": "Ki"}).fillna(values)


def trace_provenance(
    analysis: pd.DataFrame,
    ledger: pd.DataFrame,
    mapping: pd.DataFrame,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return CPI provenance, source-only measurements, and linkage diagnostics."""
    require_columns(
        analysis,
        ANALYSIS_KEY + ["pair_id", "uniprot_accession"],
        "analysis input",
    )
    require_columns(
        ledger,
        [
            "endpoint",
            "sequence_sha256",
            "source",
            "exclusion_status",
            "original_inchikey",
            "original_smiles",
        ],
        "measurement ledger",
    )
    if analysis.duplicated(ANALYSIS_KEY).any():
        raise ValueError("Analysis input contains duplicate endpoint/protein/compound CPI keys")

    mapped = map_ledger_compounds(ledger, mapping)
    mapped["endpoint"] = normalize_endpoint(mapped["endpoint"])
    mapped["protein_sequence_id"] = mapped["sequence_sha256"]
    mapped["compound_id"] = mapped["standardized_id"]
    retained = mapped.loc[
        mapped["standardized_id"].notna()
        & mapped["exclusion_status"].isin(RETAINED_STATUSES)
    ].copy()

    analysis_keys = analysis[ANALYSIS_KEY].drop_duplicates()
    contributing = retained.merge(
        analysis_keys,
        on=ANALYSIS_KEY,
        how="inner",
        validate="many_to_one",
    )

    optional_aggregations = {}
    provenance_sets = {
        "measurement_uid": "source_measurement_uids",
        "source_row_number": "source_row_ids",
        "BindingDB_Reactant_set_id": "reactant_set_ids",
        "article_doi": "source_document_dois",
        "bindingdb_entry_doi": "bindingdb_entry_dois",
        "pmid": "source_pmids",
        "chembl_ligand_id": "chembl_ligand_ids",
    }
    for input_column, output_column in provenance_sets.items():
        if input_column in contributing:
            optional_aggregations[output_column] = (input_column, join_unique)
    source_summary = (
        contributing.groupby(ANALYSIS_KEY, as_index=False)
        .agg(
            source_set=("source", join_unique),
            contributing_measurement_rows=("source", "size"),
            requested_source_measurement_rows=("source", lambda x: int(x.eq(source).sum())),
            **optional_aggregations,
        )
    )
    cpi = analysis.merge(source_summary, on=ANALYSIS_KEY, how="left", validate="one_to_one")
    has_requested = cpi["requested_source_measurement_rows"].fillna(0).gt(0)
    cpi["source_class"] = "unresolved_source"
    resolved = cpi["source_set"].notna()
    cpi.loc[resolved, "source_class"] = "non_requested_source"
    cpi.loc[has_requested, "source_class"] = "requested_source_mixed_with_other_sources"
    cpi.loc[has_requested & cpi["source_set"].eq(source), "source_class"] = (
        "requested_source_only"
    )

    source_measurements = contributing.loc[contributing["source"].eq(source)].copy()
    analysis_metadata = analysis[
        ANALYSIS_KEY
        + [
            column
            for column in [
                "pair_id",
                "uniprot_accession",
                "standardized_smiles",
                "observed_pAffinity",
                "predicted_cpi_score",
            ]
            if column in analysis.columns
        ]
    ].rename(
        columns={
            "pair_id": "analysis_pair_id",
            "uniprot_accession": "analysis_uniprot_accession",
            "standardized_smiles": "analysis_standardized_smiles",
            "observed_pAffinity": "analysis_observed_pAffinity",
            "predicted_cpi_score": "analysis_predicted_cpi_score",
        }
    )
    source_measurements = source_measurements.merge(
        analysis_metadata,
        on=ANALYSIS_KEY,
        how="left",
        validate="many_to_one",
    )

    diagnostics = {
        "analysis_cpi": int(len(analysis)),
        "ledger_measurement_rows": int(len(ledger)),
        "ledger_rows_mapped": int(mapped["standardized_id"].notna().sum()),
        "retained_mapped_measurement_rows": int(len(retained)),
        "contributing_measurement_rows": int(len(contributing)),
        "source_measurement_rows": int(len(source_measurements)),
        "source_associated_cpi": int(has_requested.sum()),
        "unresolved_source_cpi": int(cpi["source_class"].eq("unresolved_source").sum()),
    }
    return cpi, source_measurements, diagnostics


def summarize_stratum(
    label: str,
    frame: pd.DataFrame,
    source: str,
) -> dict[str, object]:
    requested = frame.loc[frame["requested_source_measurement_rows"].fillna(0).gt(0)]
    return {
        "analysis_set": label,
        "all_unique_cpi": len(frame),
        "all_unique_proteins": frame["protein_sequence_id"].nunique(),
        "all_unique_compounds": frame["compound_id"].nunique(),
        "source": source,
        "source_associated_unique_cpi": len(requested),
        "source_associated_unique_proteins": requested["protein_sequence_id"].nunique(),
        "source_associated_unique_compounds": requested["compound_id"].nunique(),
        "source_cpi_share_percent": 100 * len(requested) / len(frame) if len(frame) else float("nan"),
        "source_only_cpi": int(requested["source_class"].eq("requested_source_only").sum()),
        "source_mixed_cpi": int(
            requested["source_class"].eq("requested_source_mixed_with_other_sources").sum()
        ),
        "source_measurement_rows": int(requested["requested_source_measurement_rows"].sum()),
        "all_measurement_rows_in_source_associated_cpi": int(
            requested["contributing_measurement_rows"].sum()
        ),
        "unresolved_source_cpi": int(frame["source_class"].eq("unresolved_source").sum()),
    }


def build_summary(
    cpi: pd.DataFrame,
    source: str,
    exclude_endpoint: str,
    exclude_uniprots: list[str],
) -> pd.DataFrame:
    rows = [
        summarize_stratum(endpoint, frame, source)
        for endpoint, frame in cpi.groupby("endpoint", sort=False)
    ]
    if exclude_uniprots:
        endpoint_frame = cpi.loc[cpi["endpoint"].eq(exclude_endpoint)]
        sensitivity = endpoint_frame.loc[
            ~endpoint_frame["uniprot_accession"].isin(exclude_uniprots)
        ]
        label = f"{exclude_endpoint} (without {','.join(exclude_uniprots)})"
        rows.append(summarize_stratum(label, sensitivity, source))
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    analysis = pd.read_csv(args.analysis_input, low_memory=False)
    ledger = pd.read_csv(args.measurement_ledger, low_memory=False)
    mapping = pd.read_csv(args.compound_mapping, low_memory=False)

    cpi, source_measurements, diagnostics = trace_provenance(
        analysis, ledger, mapping, args.source
    )
    summary = build_summary(
        cpi,
        args.source,
        args.exclude_endpoint,
        args.exclude_uniprot,
    )
    source_cpi = cpi.loc[cpi["requested_source_measurement_rows"].fillna(0).gt(0)].copy()
    token = safe_token(args.source)
    summary_path = args.output_dir / f"{token}_source_summary.csv"
    cpi_path = args.output_dir / f"{token}_associated_cpi_records.csv"
    measurements_path = args.output_dir / f"{token}_measurement_records.csv"
    summary.to_csv(summary_path, index=False)
    source_cpi.to_csv(cpi_path, index=False)
    source_measurements.to_csv(measurements_path, index=False)

    sensitivity_paths = []
    if args.exclude_uniprot:
        sensitivity = source_cpi.loc[
            source_cpi["endpoint"].eq(args.exclude_endpoint)
            & ~source_cpi["uniprot_accession"].isin(args.exclude_uniprot)
        ]
        excluded_token = "_".join(safe_token(value) for value in args.exclude_uniprot)
        path = args.output_dir / (
            f"{token}_associated_cpi_{safe_token(args.exclude_endpoint)}_without_{excluded_token}.csv"
        )
        sensitivity.to_csv(path, index=False)
        sensitivity_paths.append(str(path))

    audit = {
        "source": args.source,
        "excluded_exact_pair_status": EXCLUDED_STATUS,
        "exclude_endpoint": args.exclude_endpoint,
        "exclude_uniprot": args.exclude_uniprot,
        "inputs": {
            "analysis_input": {"path": str(args.analysis_input), "sha256": sha256(args.analysis_input)},
            "measurement_ledger": {
                "path": str(args.measurement_ledger),
                "sha256": sha256(args.measurement_ledger),
            },
            "compound_mapping": {
                "path": str(args.compound_mapping),
                "sha256": sha256(args.compound_mapping),
            },
        },
        "diagnostics": diagnostics,
        "outputs": {
            "summary": str(summary_path),
            "source_associated_cpi": str(cpi_path),
            "source_measurements": str(measurements_path),
            "sensitivity": sensitivity_paths,
        },
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
        },
    }
    (args.output_dir / "provenance_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
