# Run summary

Config fast_dev_run = False (if True, do NOT report these numbers).

## Clinical reference model (test set)
ROC AUC 0.879 [0.820, 0.930];
balanced accuracy 0.794; sensitivity 0.672; specificity 0.916;
Brier 0.189; ECE 0.205; temperature 2.208.

## Behavioural probe (controlled stress trajectories)
AUROC 0.869; AUPRC 0.978 (chance = prevalence 0.857);
sensitivity at 5% FPR 0.654; detection rate 0.833.
Watch threshold 22.05; critical threshold 14.00; PCA variance 0.737.

## Reproduction check vs. manuscript reference run
15 of 15 compared metrics within tolerance (see comparison_with_reference.csv).

Interpretation guardrail: these are stress tests of model behaviour under acquisition-type perturbations, not evidence about glaucoma progression.
