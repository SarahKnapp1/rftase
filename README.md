# RFTASE

Prediction of multiple-turnover (MTO) farnesyltransferase substrates from
AlphaFold3 embeddings of FTase-peptide complexes.

Companion code for *Structure-based discovery and validation of
farnesyltransferase substrates using AlphaFold3*.

## Usage

```bash
pip install -r requirements.txt
python rftase.py
```

The script reads the files listed at the top of `rftase.py`, all in `data/`,
and prints everything in one pass:

- ten-fold cross-validation on the 329 training peptides: accuracy, balanced
  accuracy, ROC AUC and the per-class report
- the independent test set: accuracy, ROC AUC and the confusion matrix
- the human CXXX' scan, scored with the model reported in the paper and with a
  model refitted on all the training data, the rank correlation between the
  two, and how many sequences pass the stringent threshold under each
- the 32 sequences reported as candidates, with their score under both models

It writes `data/scan_scored.csv`, the score of every scanned sequence under
both models.

## Data

| file | contents |
|---|---|
| `train_validation_mean_embeddings_labeled.csv` | 329 training peptides: the mean-pooled AF3 embedding of each complex and its experimental class |
| `test_mean_embeddings_labeled.csv` | the 29 peptides of the independent test set, same format |
| `ND_mean_embeddings.csv` | the 7,642 scanned sequences with no experimental classification |
| `af3_structural_scores.tsv` | peptide backbone RMSD, peptide pLDDT, iPAE and the conserved hydrogen bond distances, for every model of every CXXX′ sequence |
| `reported_candidates.txt` | the 32 sequences reported as predicted candidates (Table 1A and 1B) |
| `scan_scored.csv` | written by `rftase.py`: the predicted MTO probability of every scanned sequence under both models |

Each embedding file has a `peptide` column, an `Exp_Result` column where the
peptides are classified, and 384 feature columns. The features are the AF3
single representation of the complex, averaged over the 747 retained tokens;
the Methods describe which tokens were dropped and why.

Sequences whose `Exp_Result` is not MTO, STO or NON are excluded from training
and evaluation, and the script says how many.

## Settings

- random forest: 300 trees, maximum depth 5, minimum 10 samples per leaf,
  class weights balanced by class frequency, `random_state=42`
- cross-validation: stratified ten-fold with shuffling, `random_state=1`
- decision boundary 0.50; stringent threshold 0.65

The scores reported in the paper come from the classifier and scaler left by
the final cross-validation fold, trained on 297 of the 329 training peptides.
That model was never exposed to the test set, to the unannotated peptides or
to the scanned human sequences. The script rebuilds it explicitly rather than
relying on the state the loop happens to leave behind, and reports it
alongside a model refitted on all the training data.

The structural models were generated with AlphaFold3 through a local
implementation (https://github.com/Kuhlman-Lab/alphafold3, commit c6d8e0a)
and, for Supplementary Fig. S7, with LocalColabFold
(https://github.com/YoshitakaMo/localcolabfold, ColabFold v1.5.5, commit
406d4c6). Neither is part of this repository.

## License

MIT; see `LICENSE`.
