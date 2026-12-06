# HuffPost News Category Classification

**From recurrent neural networks to contextual transfer learning**

DX703 applied NLP course project by Deeksha. Predicts one of 41 editorial categories from a headline and short description. Compares six configurations using a shared stratified sample and validation-based selection.

## Architecture

![Architecture](assets/system_architecture.png)

## Data and methodology

- [HuffPost dataset mirror](https://huggingface.co/datasets/khalidalt/HuffPost): 200,853 raw records; 200,341 after cleaning. Raw data is not redistributed here.
- Remove empty records, conflicting labels and exact duplicate normalized texts. Sample 30,000 records with seed 42; stratified 70/15/15 train/validation/test split. Fit vocabulary on training data only; verify exact-text disjointness.
- Compare embedding/average pooling, bidirectional GRU, dropout and class-weighted variants, frozen DistilBERT, and adaptation of its final transformer block.
- Select by validation macro-F1; restore minimum-validation-loss checkpoint and evaluate the locked winner on the held-out test set.

## Validation results

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| Baseline | 46.22% | .2225 | .4115 |
| BiGRU | 40.00% | .1547 | .3357 |
| BiGRU + dropout | 39.49% | .1755 | .3514 |
| BiGRU + weights | 30.33% | .2343 | .3254 |
| Frozen DistilBERT | 58.29% | .4374 | .5533 |
| Adapted DistilBERT | 63.20% | .5192 | .6191 |

![Validation comparison](assets/validation_comparison_1.png)

## Held-out test results

Selected adapted DistilBERT: accuracy **62.44%**, macro-F1 **0.4961**, weighted F1 **0.6068** on 4,500 examples. These are saved experimental results, not a new run.

![Test confusion matrix](assets/test_confusion_matrix_1.png)

![Runtime tradeoff](assets/runtime_tradeoff_1.png)

Pretrained contextual representations provided larger gains than recurrent complexity alone. Class weighting modestly improved macro-F1 over the baseline at the expense of accuracy. Adaptation improved validation scores but cumulative training took approximately 121 minutes. Overlapping editorial categories and minority-class errors remain challenges.

## Reproduce

Create a Python environment compatible with TensorFlow and PyTorch, install `pip install -r requirements.txt`, then launch Jupyter and run `huffpost_classification.ipynb` sequentially. Internet access is required to retrieve the dataset and pretrained model. The original notebook includes a package installation cell. Dependencies are unpinned; exact environment versions were not established. CPU training can take hours. No trained checkpoints are included.

## Limitations

Single seed and bounded sample; random splits do not establish temporal generalization; near-duplicate leakage remains possible. Inference latency and memory were not measured. Human review is recommended for editorial tagging. Dataset reuse permissions and course publication rules should be checked before redistribution or public release.

## References and disclosure

- [DistilBERT paper](https://arxiv.org/abs/1910.01108)
- [GRU paper](https://arxiv.org/abs/1406.1078)
- [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)

ChatGPT assisted with technical guidance, debugging, interpretation and writing. The author executed the original training and evaluation. This portfolio edition retains the implementation and authored analysis, removes saved notebook outputs and assignment prompt-only cells, and includes original aggregate charts. It has not been rerun.
