# External dataset preparation

This directory documents the construction of the BindingDB quantitative-
affinity datasets and the approved-compound DrugBank screening library. The
source databases are not redistributed in this repository. Users must obtain
them under the terms of their respective providers and run the preparation
scripts locally.

Ligand preprocessing in both workflows is limited to parsing and isomeric
canonical SMILES generation with RDKit. The scripts do not desalt, neutralize,
or perform tautomer standardization.

## BindingDB

### Source data

Use the date-stamped `BindingDB_All_202609_tsv.zip` input used by the reported
analysis. Date-stamped whole-database TSV releases are available from the
[official BindingDB download page](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp).
For a permanently archived release, use the BindingDB collection linked from
that page rather than silently substituting the current monthly release. Record
the downloaded filename and provider checksum; the preparation manifest also
records the local file's SHA-256 digest. The analysis uses only records assigned
to *Pseudomonas aeruginosa* by scientific name.

### Record selection

Ki, Kd, and IC50 are handled as three separate datasets because they represent
different measurements. A record is retained when all of the following
conditions are satisfied:

1. the target organism field contains *Pseudomonas aeruginosa*;
2. the Ki, Kd, or IC50 value is recorded in the corresponding nM column;
3. the value is positive and finite, and its relation is exactly `=`;
4. the target contains one protein chain;
5. a UniProt accession and a BindingDB target sequence are available;
6. the BindingDB sequence exactly matches the UniProt canonical sequence
   retrieved on 2026-09-23;
7. the target name does not indicate a mutant, variant, engineered protein,
   partial sequence, fragment, construct, or truncated protein; and
8. the canonical protein sequence contains no more than 1,022 residues, which
   is the ESM-2 input limit used in this study.

Ligand SMILES are parsed and converted to isomeric canonical SMILES with
RDKit. Structures that RDKit cannot parse are excluded. No desalting,
neutralization, or tautomer standardization is performed.

The measured value is converted to pAffinity as

```text
pAffinity = 9 - log10(affinity in nM)
```

Replicate measurements for the same UniProt accession, canonical SMILES, and
endpoint are represented by the median pAffinity. Ki, Kd, and IC50 remain
separate throughout preparation and are never pooled with one another.

### Reproduction

The reference analysis used UniProt canonical sequences retrieved through the
UniProt REST API on 2026-09-23.

```bash
python src/prepare_bindingdb.py \
  --input /path/to/BindingDB_All_202609_tsv.zip \
  --output-dir outputs/bindingdb
```

The command writes separate
`pseudomonas_aeruginosa_ki.csv`,
`pseudomonas_aeruginosa_kd.csv`, and
`pseudomonas_aeruginosa_ic50.csv` files. It also writes:

- `bindingdb_measurement_ledger.csv.gz`, one row per non-empty endpoint
  measurement, including its stable measurement ID, source-row number,
  eligibility or exclusion status, original compound identifiers, protein
  sequence hash, and the BindingDB provenance fields `BindingDB
  Reactant_set_id`, `Curation/DataSource`, `Article DOI`, `BindingDB Entry DOI`,
  `PMID`, and `ChEMBL ID of Ligand`; and
- `bindingdb_compound_mapping.csv`, mapping each retained original
  InChIKey/SMILES key to a content-derived `BDBCANON-*` identifier and the
  isomeric canonical SMILES used by this preparation run; and
- `bindingdb_preparation_manifest.json`, containing the input SHA-256 digest,
  settings, ordered processing stages, overall and endpoint-specific counts,
  output hashes, and runtime versions.

The endpoint-level CPI files retain semicolon-delimited sets of the measurement
IDs, source rows, Reactant-set IDs, data sources, Article DOIs, BindingDB Entry
DOIs, PMIDs, and ChEMBL ligand IDs contributing to each median observation.
Empty literature or cross-database identifiers remain empty and are not treated
as evidence of absence.

### Measurement-source provenance after STITCH-pair exclusion

The final CPI-level analysis can be traced back to the retained BindingDB
measurement rows with `src/audit_bindingdb_provenance.py`. This is a separate
step from construction of the BindingDB endpoint files above. It requires:

1. the final CPI-level analysis input after excluding exact pre-existing
   STITCH pairs;
2. `bindingdb_measurement_ledger.csv.gz` from `prepare_bindingdb.py`, after an
   exact-STITCH exclusion step has changed retained matching rows to
   `excluded_exact_pair_in_S` and retained nonmatching rows to
   `retained_no_exact_pair_in_S`;
3. the original-to-standardized compound mapping used by the analysis.

For example, the following command extracts ChEMBL provenance and also
constructs the prespecified Ki sensitivity set without UniProt `P14756`:

```bash
python src/audit_bindingdb_provenance.py \
  --analysis-input /path/to/analysis_input_after.csv.gz \
  --measurement-ledger /path/to/bindingdb_measurement_ledger.csv.gz \
  --compound-mapping /path/to/bindingdb_compound_mapping.csv \
  --source ChEMBL \
  --exclude-endpoint Ki \
  --exclude-uniprot P14756 \
  --output-dir outputs/bindingdb_chembl_provenance
```

The script writes:

- `chembl_source_summary.csv`: endpoint-level denominators and counts;
- `chembl_associated_cpi_records.csv`: one row per final CPI containing at
  least one retained ChEMBL measurement;
- `chembl_measurement_records.csv`: the retained ChEMBL measurement rows that
  contributed to those CPI-level observations;
- an optional Ki sensitivity CSV when `--exclude-uniprot` is supplied; and
- `provenance_audit.json`: input hashes, parameters, linkage coverage, runtime
  versions, and output paths.

A CPI is classified as source-only, mixed-source, non-source, or unresolved.
An unresolved source is never treated as evidence that the CPI is not present
in the requested source. Replicate measurement rows are retained because the
CPI-level observed affinity is calculated from those measurements. Compound
mapping first uses the exact original InChIKey/SMILES key and uses an InChIKey
fallback only when that InChIKey maps uniquely to one standardized compound.

## DrugBank

### Source and license

DrugBank version 5.1.12 was obtained under an Academic License. DrugBank data
are not included in this repository. Each user must obtain an appropriately
licensed DrugBank 5.1.12 XML file directly from DrugBank.

### Approved-compound selection and PAINS filtering

The screening library is constructed as follows:

1. retain records whose DrugBank `groups` field contains `approved`;
2. remove records without a SMILES value;
3. convert the supplied SMILES to an isomeric canonical SMILES with RDKit;
4. remove structures that RDKit cannot parse; and
5. apply all RDKit PAINS catalogs (PAINS A, PAINS B, and PAINS C) and remove
   every compound matching at least one catalog.

The supplied structures are converted to isomeric canonical SMILES only. The
script does not desalt, neutralize, or perform tautomer standardization.

### Reproduction

The script accepts either a plain DrugBank XML file or a ZIP archive containing
one XML file.

```bash
python src/prepare_drugbank.py \
  --input /path/to/drugbank_5.1.12.xml.zip \
  --output outputs/drugbank_approved.csv
```

The resulting CSV contains the retained DrugBank identifier as `Compound_ID`
and its canonical structure as `SMILES`, matching the BaCNet compound-input
convention.

## External 15-target benchmark

The external benchmark dataset was obtained from Wong *et al.*,
“Benchmarking AlphaFold-enabled molecular docking predictions for antibiotic
discovery,” *Molecular Systems Biology* **18**, MSB202211081 (2022),
[doi:10.15252/msb.202211081](https://doi.org/10.15252/msb.202211081).

The source benchmark comprised 17 *E. coli* K-12 protein targets. The BaCNet
evaluation excluded the following two proteins:

- RpoB (`rpoB`; UniProt `P0A8V2`)
- RpoC (`rpoC`; UniProt `P0A8T7`)

The remaining 15 targets constitute the external benchmark reported in this
study. The complete list of gene names, UniProt accessions, and inclusion status
is provided in `external_benchmark_targets.csv`. Protein sequences can be
retrieved using the corresponding UniProt accessions.
