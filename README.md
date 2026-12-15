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

## Acknowledgments

The model inputs, training sampler, and graph utilities build on [MMRec](https://github.com/enoche/MMRec). Its [license](licenses/MMRec-GPL-3.0.txt) is included. The datasets remain subject to the terms of their respective providers.
