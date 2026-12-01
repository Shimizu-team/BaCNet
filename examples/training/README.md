# Training data

The curated interaction dataset and its fixed training, validation, and test
assignments are available from Zenodo:

- **DOI:** [10.5281/zenodo.24666917](https://doi.org/10.5281/zenodo.24666917)

Large training files and embeddings are not stored directly in this Git
repository. After downloading the deposited data, configure their local paths
in `configs/train_example.yaml`. BaCNet reads the provided `transformed_score`
values directly and does not apply Box-Cox transformation, min-max scaling,
clipping, or thresholding during training.

In the data-construction workflow, `stitch_score` denotes the STITCH
`combined_score` divided by 1,000. Box-Cox transformation followed by min-max
scaling produces `transformed_score`, which is the value deposited on Zenodo
and consumed by the training code. `stitch_score` may be retained as provenance
metadata but is not a required training column.

Required links columns:

- `protein_id`: protein identifier in BaCNet format
- `compound_id`: chemical identifier in BaCNet format
- `transformed_score`: finite, already transformed regression target deposited on Zenodo
- `split`: one of `train`, `validation`, or `test`

The split strategy is protein-held-out. Unique proteins were randomly
partitioned into training, validation, and internal test sets at approximate
proportions of 80%, 10%, and 10%, respectively, using random seed 123. All CPI
records associated with the same protein were assigned to the corresponding
subset, ensuring that no protein identifier was shared across the three
subsets. Because individual proteins were associated with different numbers of
compounds, the resulting CPI-record proportions were approximately 81%/9%/10%
for training/validation/internal test.

The supplied links files are already split, and their assignments are
authoritative; the training CLI does not recreate the split. If different
protein identifiers can represent the same amino-acid sequence, add a
`protein_group_id` column containing the sequence-equivalence group. Otherwise,
`protein_id` is used directly.

Embedding files must be PyTorch-serialized dictionaries with CPU-compatible
values and the following dimensions:

- protein ESM-2: 5,120
- Morgan fingerprint: 1,024
- Chemical Checker A1-A5/B1-B5: 1,280
- ChemBERTa CLS: 384

Run a test-only smoke training without real data:

```bash
python src/train.py --config configs/train_smoke.yaml --synthetic
```
