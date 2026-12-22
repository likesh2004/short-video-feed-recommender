# KuaiRand-1K Short-Video Feed Recommendation System

[![Open LightGBM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likesh2004/short-video-feed-recommender/blob/main/kuairand_lightgbm.ipynb) **LightGBM (Path A, CPU)**  
[![Open MMOE in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likesh2004/short-video-feed-recommender/blob/main/kuairand_mmoe.ipynb) **DIN v2 + MMOE v2 + Two-Tower (Path B, T4 GPU)**

End-to-end, leak-free feed recommendation benchmark built on **KuaiRand-1K** and designed for **Google Colab free tier** (~12.7 GB RAM, T4 GPU).

Compares two complete approaches on **both standard (`test_std`) and unbiased random-exposure (`test_rand`) logs**, complete with interactive **Gradio** live feed demos:

* **`kuairand_lightgbm.ipynb` (Path A, CPU):** 4 separate LightGBM models (`is_click`, `long_view`, `is_like`, and `log1p(play_time_ms)`) combined with validation-fitted z-score normalization (`path_a_lgbm.pkl`).
* **`kuairand_mmoe.ipynb` (Path B, T4 GPU):** Regularized **`DIN v2`** (attention over last-20 watch history) + **`MMOE v2`** (multi-task: `is_click`, `long_view`, `is_like`) + **`Two-Tower v2` + `FAISS`** hybrid retrieval (`path_b_bundle.pkl`, `.pt` weights, `faiss_index.bin`).

---

## Dataset Summary (KuaiRand-1K)

* Raw logs: `std1` (5,055,984 rows, Apr 8–21), `std2` (6,657,061 rows, Apr 22–May 8), `log_random` (43,028 rows, Apr 22–May 8), `users` (1,000 × 31), `videos` (4,371,868 × 12).
* Filtered to `video_type == 'NORMAL'` and split strictly chronologically (zero overlap between Train/Val and `log_random`):
  * **Train:** 4,029,993 rows (first 80% of `std1`)
  * **Val:** 1,007,499 rows (last 20% of `std1`)
  * **Test (`std`):** 6,616,146 rows (`std2`)
  * **Test (`rand`, unbiased):** 42,598 rows (`log_random`)
* **44 features** (`<UNK> = 0`, `video_id` kept if `>= 5` Train views → vocabulary size `158,071`).
* Random-log positive rates: `is_click` 17.412%, `long_view` 8.415%, `is_like` 0.555%, `is_follow` 0.019%, `is_hate` 0.081%.
* `video_features_statistic_1k.parquet` (3.1 GB) is intentionally **skipped** to avoid Colab RAM crashes and 1-month aggregate data leakage.

---

## Benchmark Results

### Unbiased Test (`test_rand` — `log_random`)

| Model | Target | AUC | GAUC | NDCG@10 |
| :--- | :--- | :---: | :---: | :---: |
| Random baseline | `long_view` | 0.4976 | 0.5052 | 0.2651 |
| Popularity baseline | `long_view` | 0.5686 | 0.5745 | 0.3482 |
| LightGBM (Path A) | `is_click` | 0.6897 | **0.5503** | **0.3713** |
| LightGBM (Path A) | `long_view` | 0.7027 | 0.5841 | 0.3246 |
| LightGBM (Path A) | `is_like` | 0.9008 | 0.5730 | 0.2219 |
| LightGBM Combined | `long_view` | 0.6972 | 0.5695 | 0.3035 |
| **`DIN v2` (Path B)** | `long_view` | 0.6997 | **0.5874** | **0.3376** |
| `MMOE v2` (Path B) | `is_click` | 0.6574 | 0.5442 | 0.3690 |
| `MMOE v2` (Path B) | `long_view` | 0.6925 | 0.5858 | 0.3177 |
| **`MMOE v2` (Path B)** | `is_like` | 0.8920 | **0.5823** | **0.2430** |

* Watch-time regression (`log1p(play_time_ms)`): LightGBM `RMSE = 1.9294` (`test_std`), `1.5730` (`test_rand`).

### Standard Biased Test (`test_std` — `std2`)

| Model | Target | AUC | GAUC | NDCG@10 |
| :--- | :--- | :---: | :---: | :---: |
| Popularity baseline | `long_view` | 0.5146 | 0.5103 | 0.4710 |
| LightGBM (Path A) | `is_click` | 0.7695 | **0.6581** | **0.6455** |
| LightGBM (Path A) | `long_view` | 0.7878 | **0.6851** | **0.6093** |
| LightGBM (Path A) | `is_like` | 0.9128 | **0.6361** | 0.0786 |
| `DIN v2` (Path B) | `long_view` | 0.7786 | 0.6780 | 0.5664 |
| `MMOE v2` (Path B) | `is_click` | 0.7545 | 0.6491 | 0.5957 |
| `MMOE v2` (Path B) | `long_view` | 0.7748 | 0.6710 | 0.5114 |
| `MMOE v2` (Path B) | `is_like` | 0.8863 | 0.6086 | 0.0486 |

### Retrieval (`Two-Tower v2` + `FAISS IndexFlatIP(64)`)

* Training InfoNCE avg loss (`batch_size=512`, random `6.24`): `6.1374` → `5.9307` → `5.7016`.
* `Recall@200 (test_std)`: **0.40%** (2,000 pos) vs. `0.13%` random baseline.
* `Recall@200 (test_rand)`: **0.15%** (1,347 pos) vs. `0.13%` random baseline.

---

## Key Engineering Takeaways

1. **Global `AUC` vs. `GAUC`:** On `is_like (std)`, global `AUC = 0.9128` looks huge while `GAUC = 0.6361`—global AUC mainly predicts *which users tend to like videos*, whereas `GAUC` measures true per-user feed ranking.
2. **Exposure Bias Gap:** Every model drops ~0.06–0.11 `GAUC` from `test_std` to unbiased `test_rand`.
3. **Overfitting Fix (v1 → v2):** Adding `dnn_dropout=0.3`, `l2_reg_embedding=1e-3`, `lr=5e-4`, and best-epoch restore boosted `DIN` `test_rand GAUC` (`0.5542` → `0.5874`) and `MMOE` `is_like` (`0.5419` → `0.5823`).
4. **In-Batch False-Negative Masking:** With only 1,000 users, `batch_size=1024` puts multiple positives from the same user inside the same batch. Masking same-user and same-video off-diagonals fixed `Two-Tower` loss collapse (`6.79` → `5.70`).
5. **Low-RAM Colab Preprocessing:** Joining 4.37M videos with 11.7M logs in `pandas` OOM-crashes Colab's 12.7 GB RAM; switching the join/encoder fit to **DuckDB** + chunked **PyArrow** writes keeps peak RAM low.

---

## How to Run on Google Colab

1. Download **KuaiRand-1K** from [kuairand.com](https://kuairand.com) and convert the CSVs to Parquet.
2. Place the Parquet files in Google Drive at:
   ```text
   MyDrive/KuaiRand-feed/
   ├── parquets/     # log_standard_*.parquet, log_random_*.parquet, user_features_1k.parquet, video_features_basic_1k.parquet
   └── artifacts/    # Empty folder — notebooks save outputs here
   ```
3. Open either notebook in Colab:
   * **`kuairand_lightgbm.ipynb`** → keep **CPU** runtime → Run all cells.
   * **`kuairand_mmoe.ipynb`** → switch to **T4 GPU** runtime → Run all cells *(reuses preprocessed Parquets if you ran the LightGBM notebook first)*.
4. Note: if `deepctr-torch` hits a NumPy 2.x `_ARRAY_API` error, run `pip install "numpy<2"` and restart the Colab runtime.

---

## Interactive Simulation Modules (`simulation/`)

Three standalone **Gradio** simulation apps load your saved Google Drive artifacts directly (override path via `--art-dir` or `KUAIRAND_ART_DIR`):

* **`simulation/sim_lightgbm.py`** — Path A (**LightGBM**) standalone simulator (CPU, Top-K slider, `Skip / Seen`, `Reset Session`).
* **`simulation/sim_mmoe.py`** — Path B (**`Two-Tower + FAISS` → `MMOE v2`**) standalone simulator with live last-20 history (`Watch Long`, `Like`, `Skip`, `Reset Session`).
* **`simulation/sim_combined.py`** — Combined switcher & **Side-by-Side Compare** simulator ranking the exact same candidate pool with both LightGBM and `MMOE v2` (shows overlap count live).

### Run on Google Colab (after mounting Drive)
```bash
!git clone https://github.com/likesh2004/short-video-feed-recommender.git
%cd short-video-feed-recommender
!pip install -q -r requirements.txt

# Pick any one:
!python simulation/sim_lightgbm.py --share
!python simulation/sim_mmoe.py --share
!python simulation/sim_combined.py --share
```

### Run Locally
```bash
python simulation/sim_combined.py --art-dir path/to/artifacts
```

---

## Known Limitations & Next Steps

* **Retrieval (`Two-Tower v2`):** `test_rand Recall@200` is still close to random (`0.15%` vs `0.13%`) across 158K candidate videos after 3 epochs; the Gradio demo therefore blends **150 FAISS candidates + 50 popular Train videos**.
* **No raw media:** KuaiRand-1K provides anonymized IDs and metadata only (no MP4 videos or thumbnails), so the Gradio demos render metadata cards.
* **Future upgrades:** Add LightGBM `categorical_feature` + historical user/author/tag rates, train `Two-Tower` longer with richer features (e.g., `music_type`, `duration_ms`), evaluate `PLE`, add popularity debiasing (clipped SNIPS), and test rare targets (`is_follow`, `is_hate`) on KuaiRand-Pure.
