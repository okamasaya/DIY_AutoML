# Cross-check on published blind-validation datasets

[Japanese report](README.md)

December 20, 2026. UC_AutoMaiL 0.4.1b4, AutoGluon Tabular and TimeSeries 1.6.3, and H2O-3 AutoML 3.46.0.12 were compared on five already-published synthetic archives. Source archive SHA-256 digests, training and evaluation partitions, model selection settings, predictions, and scoring scripts are recorded. This is a retrospective comparison on public references.

## Main findings

On the nine independent churn-prediction datasets, all three libraries had high internal holdout macro F1 with unprocessed input but much lower F1 on independent new rows. Excluding unavailable features, deduplicating rows, and grouping repeated customers improved generalization across all three.

| Mean macro F1 across nine cases | UC_AutoMaiL | AutoGluon | H2O |
| --- | ---: | ---: | ---: |
| Raw, internal holdout | 0.9406 | 0.9404 | 0.9343 |
| Raw, independent new | 0.6789 | 0.6761 | 0.6861 |
| Prepared, internal holdout | 0.7938 | 0.7847 | 0.7756 |
| Prepared, independent new | 0.7931 | 0.7871 | 0.7735 |

![Churn comparison](churn_f1.png)

On the seven business sales forecasts, common data preparation yielded predictions within 5% relative error in 7/7 cases for UC_AutoMaiL, 7/7 for AutoGluon, and 3/7 for the H2O-3 lag-regression workflow. Mean absolute percentage errors were 1.34%, 0.78%, and 6.27%, respectively. Forecast origins and calibration/holdout times were shared. H2O-3 used an explicit lag-feature workflow.

In the supplementary comparison using 6,848 physical measurement trials, supervised corrections learned from the supplied calibration labels reduced voltage RMSE in Round 7 (UC_AutoMaiL soft constraint 0.80082 V, AutoGluon 0.42888 V, H2O 0.38979 V). In Round 8, voltage interval coverage remained around 80% for all three approaches. The physical constraint fit and supervised correction workflows used different estimation mechanisms.

These results apply to the tested synthetic cases, library versions, and limited candidate settings. Interval coverage and small task-level differences should be read within the evaluation conditions.

- [Full Japanese report](README.md)
- [Result ZIP with scripts, predictions, protocols and detailed metrics](benchmark_results.zip)
- [Reproduction procedure](REPRODUCE.md)
- [Source datasets](../README.md)
