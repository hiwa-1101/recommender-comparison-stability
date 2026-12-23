# How stable are model comparisons across consecutive recommender deployments?

Code, decision rules and printed results for the paper **"Significant Today, Reversed Tomorrow: How Stable Are Model Comparisons Across Consecutive Recommender Deployments?"** by Hiwa Hassanzadeh and Sadoon Azizi.

A rating-prediction pipeline is rebuilt at three consecutive deployments on each of five datasets. The deployed ensemble (AC) is compared with five alternatives, and we count how often a statistically significant difference keeps its sign at the next deployment.

## Contents

```
src/                  pipeline, blind test and analysis (run everything from the repository root)
scripts/              make_figures.py draws the five figures of the paper
results/printed/      the values behind the figures, as printed by the scripts (3 or 4 decimals)
results/logs/         terminal output of the runs reported in the paper
results/gating/       combiner hyperparameters, tuned once on Video Games
DECISION_RULES.md     what was fixed before each run, with dates, file hashes and outcomes
```

| Name | Meaning |
|---|---|
| AC | combiner fitted on all ratings between t0 and t1 (reference) |
| SC | combiner fitted only on ratings that pass the 5-core filter |
| AC3 | combiner fitted on the last three combiner windows |
| AC+P | AC plus a recency-weighted average of past newcomer errors |
| LAST, MEAN | AC plus each group's error in the previous deployment, or its mean over up to six |

`RC`, `RC+P`, `R4` and `R5` in the code and logs are earlier methods. They failed their own criteria or were set aside, and are kept for transparency.

## Redraw the figures (no data needed)

```
pip install -r requirements.txt
python scripts/make_figures.py
```

## Full reproduction

Requirements: Python 3.10 or later, several tens of gigabytes of disk space, and an NVIDIA GPU with a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/). The reported runs used Python 3.11 and PyTorch 2.14.1 (cu126) on an RTX 4080.

**1. Download.** The three development categories come from Amazon Reviews 2023. Save, for each of `Video_Games`, `Toys_and_Games` and `CDs_and_Vinyl`, the review file as `datasets/amazon2023/<Category>.jsonl` and the metadata file as `datasets/amazon2023/meta_<Category>.jsonl`:

```
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/<Category>.jsonl
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_<Category>.jsonl
```

The two blind datasets (Movies and TV; Google Local, Alabama) are fetched by a script:

```
python src/b_data.py --root datasets
```

**2. Development datasets.**

```
python src/build_protocols.py --datasets amazon_video_games amazon_toys_and_games amazon_cds_and_vinyl --skip-file-hash
python src/base_phase2.py --datasets amazon_video_games
python src/r3_clean.py --datasets amazon_video_games --hp-from amazon_video_games
python src/r4_gpu.py --compare
python src/r5_contrast.py --datasets amazon_video_games amazon_toys_and_games amazon_cds_and_vinyl
```

`r3_clean.py` on Video Games provides the frames for the CPU-against-GPU check in `r4_gpu.py --compare`, which must end with `COMPARE OK`. `r5_contrast.py` builds and caches every past deployment.

**3. Blind test.**

```
python src/b_blind.py --prepare
python src/b_blind.py --lock
python src/b_blind.py --run
python src/b_blind.py --verdict
```

**4. Tables of the paper.**

```
python src/c_tables.py
python src/c_twoway.py
```

`c_tables.py` ends with a check against R3. To fill it for all three datasets, first run `r3_clean.py` on Toys and Games and on CDs and Vinyl as well; otherwise that check is skipped for them.

## Notes

- `b_blind.py` verifies the SHA-256 of `r4_rehearsal.py`, `r5_contrast.py` and `r4_gpu.py`. `.gitattributes` turns off line-ending conversion so that the hashes also match on Windows. Do not edit these files.
- The combiner is fitted numerically. On other hardware, results can differ slightly: the newcomer error of SC on Toys and Games at s = 0 was 2.8416 on CPU and 2.8359 on GPU.
- `results/logs/` shows commands without the `src/` prefix, because they were run from the code folder. Local paths were removed from these files.
- The datasets are not redistributed here. Their own terms apply.

## Data references

Hou et al. (2024), *Bridging Language and Items for Retrieval and Recommendation*. Li et al. (2022), *UCTopic*. Yan et al. (2023), *Personalized Showcases*.

## License

MIT, see `LICENSE`.
