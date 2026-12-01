import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_bindingdb import (
    REQUIRED_COLUMNS,
    attach_compound_ids,
    canonicalize_smiles as canonicalize_bindingdb_smiles,
    curate_candidates,
    parse_measurement,
    read_candidates,
    target_name_is_excluded,
)
from prepare_drugbank import build_pains_catalog, prepare_drugbank


class BindingDBPreparationTest(unittest.TestCase):
    def test_measurements_require_positive_parseable_values(self):
        self.assertEqual(parse_measurement("=10"), ("=", 10.0))
        self.assertEqual(parse_measurement("< 3.5"), ("<", 3.5))
        self.assertIsNone(parse_measurement("0"))
        self.assertIsNone(parse_measurement("not reported"))

    def test_target_name_flags_variants_and_fragments(self):
        self.assertTrue(target_name_is_excluded("LasB A113G mutant"))
        self.assertTrue(target_name_is_excluded("protein fragment"))
        self.assertFalse(target_name_is_excluded("Elastase LasB"))

    def test_canonicalization_does_not_remove_salt_components(self):
        canonical = canonicalize_bindingdb_smiles("C[NH2+]C.[Cl-]")
        self.assertIsNotNone(canonical)
        self.assertIn(".", canonical)
        self.assertIn("[Cl-]", canonical)

    def test_duplicate_measurements_use_median_paffinity(self):
        candidates = [
            {
                "endpoint": "Ki",
                "measurement_value_nm": 10.0,
                "pAffinity": 8.0,
                "uniprot_accession": "P12345",
                "protein_sequence": "ACDE",
                "canonical_smiles": "CCO",
                "target_name": "Target",
                "BindingDB_Reactant_set_id": "1",
                "BindingDB_MonomerID": "10",
                "measurement_uid": "m1",
                "source_row_number": 2,
                "sequence_sha256": "seqhash",
                "source": "ChEMBL",
                "article_doi": "10.1000/a",
                "bindingdb_entry_doi": "10.7270/a",
                "pmid": "100",
                "chembl_ligand_id": "CHEMBL1",
            },
            {
                "endpoint": "Ki",
                "measurement_value_nm": 1000.0,
                "pAffinity": 6.0,
                "uniprot_accession": "P12345",
                "protein_sequence": "ACDE",
                "canonical_smiles": "CCO",
                "target_name": "Target",
                "BindingDB_Reactant_set_id": "2",
                "BindingDB_MonomerID": "10",
                "measurement_uid": "m2",
                "source_row_number": 3,
                "sequence_sha256": "seqhash",
                "source": "US Patent",
                "article_doi": "",
                "bindingdb_entry_doi": "10.7270/b",
                "pmid": "",
                "chembl_ligand_id": "",
            },
        ]
        cache = {"P12345": {"status": "found", "sequence": "ACDE"}}
        result = curate_candidates(candidates, cache, Counter())
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.iloc[0]["pAffinity"], 7.0)
        self.assertAlmostEqual(result.iloc[0]["measurement_value_nm"], 100.0)
        self.assertEqual(result.iloc[0]["duplicate_measurement_count"], 2)
        self.assertEqual(result.iloc[0]["source_row_ids"], "2;3")
        self.assertEqual(result.iloc[0]["measurement_uids"], "m1;m2")
        self.assertEqual(result.iloc[0]["curation_data_sources"], "ChEMBL;US Patent")
        self.assertEqual(result.iloc[0]["article_dois"], "10.1000/a")
        self.assertEqual(result.iloc[0]["bindingdb_entry_dois"], "10.7270/a;10.7270/b")
        self.assertEqual(result.iloc[0]["pmids"], "100")
        self.assertEqual(result.iloc[0]["chembl_ligand_ids"], "CHEMBL1")

    def test_measurement_ledger_retains_bindingdb_provenance(self):
        row = {column: "" for column in REQUIRED_COLUMNS}
        row.update(
            {
                "Target Source Organism According to Curator or DataSource": "Pseudomonas aeruginosa",
                "Number of Protein Chains in Target (>1 implies a multichain complex)": "1",
                "BindingDB Target Chain Sequence 1": "ACDE",
                "UniProt (SwissProt) Primary ID of Target Chain 1": "P12345",
                "Ligand SMILES": "CCO",
                "Ligand InChI Key": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                "Target Name": "Target",
                "BindingDB Reactant_set_id": "123",
                "BindingDB MonomerID": "456",
                "Curation/DataSource": "ChEMBL",
                "Article DOI": "10.1000/test",
                "BindingDB Entry DOI": "10.7270/test",
                "PMID": "999",
                "ChEMBL ID of Ligand": "CHEMBL123",
                "Ki (nM)": "=10",
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bindingdb.tsv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS, delimiter="\t")
                writer.writeheader()
                writer.writerow(row)
            candidates, ledger, counts = read_candidates(path, chunk_size=10)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(ledger), 1)
        self.assertEqual(counts["measurement_rows_with_endpoint"], 1)
        self.assertEqual(ledger[0]["source"], "ChEMBL")
        self.assertEqual(ledger[0]["article_doi"], "10.1000/test")
        self.assertEqual(ledger[0]["bindingdb_entry_doi"], "10.7270/test")
        self.assertEqual(ledger[0]["pmid"], "999")
        self.assertEqual(ledger[0]["chembl_ligand_id"], "CHEMBL123")
        self.assertEqual(ledger[0]["exclusion_status"], "pending_validation")

    def test_compound_mapping_uses_stable_content_derived_ids(self):
        candidates = [
            {
                "endpoint": "Ki",
                "measurement_value_nm": 10.0,
                "pAffinity": 8.0,
                "uniprot_accession": "P12345",
                "protein_sequence": "ACDE",
                "canonical_smiles": "CCO",
                "target_name": "Target",
                "BindingDB_Reactant_set_id": "1",
                "BindingDB_MonomerID": "10",
                "measurement_uid": "m1",
                "source_row_number": 2,
            }
        ]
        ledger = [
            {
                **candidates[0],
                "exclusion_status": "pending_validation",
                "original_inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                "original_smiles": "CCO",
            }
        ]
        cache = {"P12345": {"status": "found", "sequence": "ACDE"}}
        curated = curate_candidates(candidates, cache, Counter(), ledger)
        curated, mapping = attach_compound_ids(curated, ledger)

        self.assertTrue(curated.iloc[0]["compound_id"].startswith("BDBCANON-"))
        self.assertEqual(curated.iloc[0]["protein_sequence_id"], curated.iloc[0]["sequence_sha256"])
        self.assertEqual(mapping.iloc[0]["standardized_id"], curated.iloc[0]["compound_id"])
        self.assertEqual(mapping.iloc[0]["standardized_smiles"], "CCO")


class DrugBankPreparationTest(unittest.TestCase):
    def test_all_three_pains_catalogs_are_loaded(self):
        self.assertGreater(build_pains_catalog().GetNumEntries(), 0)

    def test_approved_group_and_missing_smiles_selection(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<drugbank xmlns="http://www.drugbank.ca">
  <drug>
    <drugbank-id primary="true">DB00001</drugbank-id>
    <groups><group>approved</group><group>investigational</group></groups>
    <calculated-properties><property><kind>SMILES</kind><value>C[NH2+]C.[Cl-]</value></property></calculated-properties>
  </drug>
  <drug>
    <drugbank-id primary="true">DB00002</drugbank-id>
    <groups><group>approved</group></groups>
    <calculated-properties />
  </drug>
  <drug>
    <drugbank-id primary="true">DB00003</drugbank-id>
    <groups><group>investigational</group></groups>
    <calculated-properties><property><kind>SMILES</kind><value>CCO</value></property></calculated-properties>
  </drug>
</drugbank>
"""
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "drugbank.xml"
            output_path = Path(directory) / "approved.csv"
            input_path.write_text(xml, encoding="utf-8")
            counts = prepare_drugbank(input_path, output_path)
            output = output_path.read_text(encoding="utf-8")
        self.assertEqual(counts["approved"], 2)
        self.assertEqual(counts["missing_smiles"], 1)
        self.assertEqual(counts["retained"], 1)
        self.assertIn("DB00001", output)
        self.assertIn("[Cl-]", output)
        self.assertNotIn("DB00003", output)


if __name__ == "__main__":
    unittest.main()
