import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_bindingdb_provenance import (  # noqa: E402
    build_summary,
    map_ledger_compounds,
    trace_provenance,
)


class BindingDBProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.analysis = pd.DataFrame(
            [
                {
                    "endpoint": "IC50",
                    "protein_sequence_id": "seq-a",
                    "compound_id": "BDBSTD1",
                    "pair_id": "seq-a::BDBSTD1",
                    "uniprot_accession": "P11111",
                },
                {
                    "endpoint": "IC50",
                    "protein_sequence_id": "seq-a",
                    "compound_id": "BDBSTD2",
                    "pair_id": "seq-a::BDBSTD2",
                    "uniprot_accession": "P11111",
                },
                {
                    "endpoint": "Ki",
                    "protein_sequence_id": "seq-b",
                    "compound_id": "BDBSTD3",
                    "pair_id": "seq-b::BDBSTD3",
                    "uniprot_accession": "P14756",
                },
                {
                    "endpoint": "Ki",
                    "protein_sequence_id": "seq-c",
                    "compound_id": "BDBSTD4",
                    "pair_id": "seq-c::BDBSTD4",
                    "uniprot_accession": "Q99999",
                },
            ]
        )
        self.mapping = pd.DataFrame(
            [
                {"original_inchikey": "IK1", "original_smiles": "CC", "standardized_id": "BDBSTD1"},
                {"original_inchikey": "IK2", "original_smiles": "CO", "standardized_id": "BDBSTD2"},
                {"original_inchikey": "IK3", "original_smiles": "CN", "standardized_id": "BDBSTD3"},
            ]
        )
        self.ledger = pd.DataFrame(
            [
                self._row("IC50", "seq-a", "IK1", "CC", "ChEMBL", "retained_for_aggregation"),
                self._row("IC50", "seq-a", "IK2", "CO", "ChEMBL", "retained_no_exact_pair_in_S"),
                self._row("IC50", "seq-a", "IK2", "CO", "US Patent", "retained_no_exact_pair_in_S"),
                self._row("Ki", "seq-b", "IK3", "CN", "US Patent", "retained_no_exact_pair_in_S"),
                self._row("IC50", "seq-a", "IK1", "CC", "ChEMBL", "excluded_exact_pair_in_S"),
            ]
        )

    @staticmethod
    def _row(endpoint, sequence, inchikey, smiles, source, status):
        return {
            "endpoint": endpoint,
            "sequence_sha256": sequence,
            "original_inchikey": inchikey,
            "original_smiles": smiles,
            "source": source,
            "exclusion_status": status,
            "measurement_uid": f"{endpoint}-{sequence}-{inchikey}-{source}-{status}",
            "source_row_number": "2",
            "BindingDB_Reactant_set_id": inchikey,
            "article_doi": "10.1000/test",
            "bindingdb_entry_doi": "10.7270/test",
            "pmid": "12345",
            "chembl_ligand_id": "CHEMBL1",
        }

    def test_source_only_mixed_non_source_and_unresolved_are_distinct(self):
        cpi, measurements, diagnostics = trace_provenance(
            self.analysis, self.ledger, self.mapping, "ChEMBL"
        )
        classes = dict(zip(cpi["compound_id"], cpi["source_class"]))
        self.assertEqual(classes["BDBSTD1"], "requested_source_only")
        self.assertEqual(classes["BDBSTD2"], "requested_source_mixed_with_other_sources")
        self.assertEqual(classes["BDBSTD3"], "non_requested_source")
        self.assertEqual(classes["BDBSTD4"], "unresolved_source")
        self.assertEqual(len(measurements), 2)
        self.assertTrue(measurements["source"].eq("ChEMBL").all())
        self.assertFalse(measurements["exclusion_status"].eq("excluded_exact_pair_in_S").any())
        self.assertEqual(diagnostics["source_associated_cpi"], 2)
        self.assertEqual(diagnostics["unresolved_source_cpi"], 1)
        first = cpi.loc[cpi["compound_id"].eq("BDBSTD1")].iloc[0]
        self.assertEqual(first["reactant_set_ids"], "IK1")
        self.assertEqual(first["source_document_dois"], "10.1000/test")
        self.assertEqual(first["bindingdb_entry_dois"], "10.7270/test")
        self.assertEqual(first["source_pmids"], "12345")
        self.assertEqual(first["chembl_ligand_ids"], "CHEMBL1")

    def test_summary_and_uniprot_sensitivity_are_reproducible(self):
        cpi, _, _ = trace_provenance(self.analysis, self.ledger, self.mapping, "ChEMBL")
        summary = build_summary(cpi, "ChEMBL", "Ki", ["P14756"])
        ic50 = summary.loc[summary["analysis_set"].eq("IC50")].iloc[0]
        sensitivity = summary.loc[summary["analysis_set"].eq("Ki (without P14756)")].iloc[0]
        self.assertEqual(ic50["all_unique_cpi"], 2)
        self.assertEqual(ic50["source_associated_unique_cpi"], 2)
        self.assertEqual(ic50["source_only_cpi"], 1)
        self.assertEqual(ic50["source_mixed_cpi"], 1)
        self.assertEqual(sensitivity["all_unique_cpi"], 1)
        self.assertEqual(sensitivity["unresolved_source_cpi"], 1)

    def test_unique_inchikey_fallback_is_labeled(self):
        ledger = self.ledger.iloc[[0]].copy()
        ledger.loc[:, "original_smiles"] = "CC |different CXSMILES annotation|"
        mapped = map_ledger_compounds(ledger, self.mapping)
        self.assertEqual(mapped.iloc[0]["standardized_id"], "BDBSTD1")
        self.assertEqual(mapped.iloc[0]["mapping_method"], "unique_inchikey_fallback")


if __name__ == "__main__":
    unittest.main()
