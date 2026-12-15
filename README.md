<h1 align="center">PRISM</h1>

<p align="center">
  <strong>PRISM:</strong><br>
  Preservative Response Denoising for Multimodal Recommendation
</p>

<p align="center">
  <img src="assets/prism.png" width="100%" alt="PRISM propagates recent interactions on a fixed item graph, calibrates the weight reaching each candidate, and combines the resulting scores with a frozen recommender.">
</p>

---

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square)

**PRISM (Personalized Response-aware Item-Structure Modeling)** keeps the item graph intact and propagates a user's recent interactions over it. At each step, PRISM compares the weight reaching a candidate with the average for that item across users. It also uses similar interaction histories to estimate what earlier steps can explain. A frozen recommender weights both adjustments according to how well the candidate matches the user.

## Install

Use Python 3.10 or later. Install [PyTorch](https://pytorch.org/get-started/locally/) for your system and CUDA version, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Datasets

All four datasets are included. Run the following command from the repository root to unpack and verify the interactions, image features, and text features in `./data/`.

```bash
python prepare_data.py
```

| Dataset | Argument | Users | Items | Reference |
| :--- | :--- | ---: | ---: | :--- |
| Baby | `baby` | 19,445 | 7,050 | [McAuley et al., SIGIR 2015](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) |
| Sports and Outdoors | `sports` | 35,598 | 18,357 | [McAuley et al., SIGIR 2015](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) |
| Clothing, Shoes and Jewelry | `clothing` | 39,387 | 23,033 | [McAuley et al., SIGIR 2015](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) |
| MicroLens-100K | `microlens` | 98,129 | 17,228 | [Ni et al., CIKM 2025](https://github.com/westlake-repl/MicroLens) |

To unpack one dataset, use `python prepare_data.py --dataset baby`. Each interaction file preserves the original `x_label` split (0 for training, 1 for validation, 2 for testing). Feature row `i` corresponds to item ID `i`.

We thank the Amazon Reviews and MicroLens teams for providing these benchmarks and the [SMORE](https://github.com/kennethorq/SMORE) authors for the preprocessed Sports and Clothing data.

## Run PRISM

Run all four datasets with one training seed.

```bash
python run.py --device cuda --seed 999
```

To run one dataset and export the top 20 items for three encoded users, use

```bash
python run.py --dataset baby --seed 999 --users 0,1,2
```

Replace `baby` with any dataset argument in the table. The runner prepares missing data and detects CUDA automatically. Pass `--device cpu` to run on CPU. Each invocation uses one training seed. For a multi-seed comparison, run each method with the same list of seeds and average each metric across runs.

## Training and evaluation

PRISM fits the backbone on training interactions only. The user–item graph, negative-sampling histories, recent queries, popularity counts and response references all use the same training split. Each query gives equal weight to the user's five most recent training interactions, or to all available training interactions if there are fewer than five.

| Stage | Model and histories | Ranking candidates |
| :--- | :--- | :--- |
| Validation | Training split | All items except training items |
| Test | Same selected checkpoint, histories and response references | All items except training and validation items |

The runner compares 64- and 128-dimensional backbones on each dataset. Baby and Clothing also include a 192-dimensional candidate. Run a single dataset independently with `--dataset`. The [backbone settings](configs/backbones.json) specify when to start validation and how long to continue if Recall@20 stops improving.

| Embedding size | First validation | Check every | Patience | Maximum epochs |
| ---: | ---: | ---: | ---: | ---: |
| 64 or 128 | 30 | 5 epochs | 4 checks | 100 |
| 192 | 14 | 2 epochs | 6 checks | 52 |

PRISM selects a checkpoint by validation Recall@20. It breaks ties by validation NDCG@20 and then by evaluation order. With the backbone frozen, it uses the same criterion to select the [scoring coefficients](configs/validation.json).

1. Compare 48 combinations of recent-history, heat-recovery and popularity weights.
2. At the selected base setting, compare the two residual weights and the reference interval level.
3. With both residuals active, vary the recent-history and popularity weights together. A negative popularity coefficient lowers the scores of items with above-average log interaction counts.
4. Compare nearby values of the heat-recovery, marginal and conditional weights together.

Every stage retains the earlier candidates and skips duplicate settings. All comparisons use the full catalog after masking training items. The search uses the existing PRISM scoring terms and performs no further gradient updates.

Before testing, PRISM checks the checkpoint and response bank against their recorded hashes and replays validation. Small numerical differences in sparse GPU operations can affect the order of nearly tied items. The replay check allows an absolute metric difference of at most `1e-7` and logs any deviation. Test metrics are calculated from the resulting rankings.

## Separate validation and testing

To inspect the selection before testing, run these two stages in a fresh output directory.

```bash
python run.py --device cuda --seed 999 --validation-only
python run.py --device cuda --seed 999 --from-selection
```

The second command evaluates the saved model directly. Use the same `--dataset`, `--seed` and `--output` values for both stages. Add `--resume` to reuse completed stages or read a saved test report.

## Outputs

Each dataset writes to `benchmark_runs/<seed>/<dataset>/` by default. Use `--output PATH` to change the root directory.

| File | Contents |
| :--- | :--- |
| `backbone_selection.json` | Chosen profile, epoch and validation scores |
| `backbones/<profile>/protocol.json` | Training and validation counts, visible histories and ranking masks |
| `calibration/selection.json` | Selected scoring parameters and validation scores |
| `calibration/test.json` | Test Recall and NDCG at 10 and 20 in `selected_result.metrics` |
| `recommendations.json` | Optional ranked items requested with `--users` |

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Acknowledgments

The model inputs, training sampler, and graph utilities build on [MMRec](https://github.com/enoche/MMRec). Its [license](licenses/MMRec-GPL-3.0.txt) is included. The datasets remain subject to the terms of their respective providers.
