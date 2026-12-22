# KuaiRand-1K Short-Video Feed Recommender

[![Open LightGBM in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likesh2004/short-video-feed-recommender/blob/main/kuairand_lightgbm.ipynb) LightGBM (CPU)  
[![Open MMOE in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likesh2004/short-video-feed-recommender/blob/main/kuairand_mmoe.ipynb) DIN, MMOE, and Two-Tower (T4 GPU)

Feed recommendation benchmark on KuaiRand-1K, built to run on Google Colab's free tier (~12.7 GB RAM, T4 GPU).

Compares two approaches on both standard logs (`test_std`) and random-exposure logs (`test_rand`):

- `kuairand_lightgbm.ipynb` (CPU): four separate LightGBM models (`is_click`, `long_view`, `is_like`, and `log1p(play_time_ms)`) combined with validation z-score weights (`path_a_lgbm.pkl`).
- `kuairand_mmoe.ipynb` (T4 GPU): regularized DIN (last-20 watch history attention), multi-task MMOE (`is_click`, `long_view`, `is_like`), and Two-Tower + FAISS retrieval (`path_b_bundle.pkl`, `.pt` weights, `faiss_index.bin`).

## Data

- Source logs: `std1` (5,055,984 rows, Apr 8-21), `std2` (6,657,061 rows, Apr 22-May 8), `log_random` (43,028 rows, Apr 22-May 8), `users` (1,000 x 31), `videos` (4,371,868 x 12).
- Filtered to `video_type == 'NORMAL'` and split chronologically so train/val do not overlap `log_random`:
  - Train: 4,029,993 rows (first 80% of `std1`)
  - Val: 1,007,499 rows (last 20% of `std1`)
  - `test_std`: 6,616,146 rows (`std2`)
  - `test_rand`: 42,598 rows (`log_random`)
- 44 input features (`0` reserved for unknown/rare IDs; `video_id` kept if it appears at least 5 times in train, vocab size 158,071).
- Positive rates in `log_random`: `is_click` 17.412%, `long_view` 8.415%, `is_like` 0.555%, `is_follow` 0.019%, `is_hate` 0.081%.
- `video_features_statistic_1k.parquet` (3.1 GB) is skipped to stay within Colab RAM and avoid aggregate target leakage.

## Results

### Random exposure test (`test_rand`)

| Model | Target | AUC | GAUC | NDCG@10 |
| :--- | :--- | :---: | :---: | :---: |
| Random | `long_view` | 0.4976 | 0.5052 | 0.2651 |
| Popularity | `long_view` | 0.5686 | 0.5745 | 0.3482 |
| LightGBM | `is_click` | 0.6897 | 0.5503 | 0.3713 |
| LightGBM | `long_view` | 0.7027 | 0.5841 | 0.3246 |
| LightGBM | `is_like` | 0.9008 | 0.5730 | 0.2219 |
| LightGBM combined | `long_view` | 0.6972 | 0.5695 | 0.3035 |
| DIN | `long_view` | 0.6997 | 0.5874 | 0.3376 |
| MMOE | `is_click` | 0.6574 | 0.5442 | 0.3690 |
| MMOE | `long_view` | 0.6925 | 0.5858 | 0.3177 |
| MMOE | `is_like` | 0.8920 | 0.5823 | 0.2430 |

LightGBM watch-time RMSE (`log1p(play_time_ms)`): 1.9294 on `test_std`, 1.5730 on `test_rand`.

### Standard test (`test_std`)

| Model | Target | AUC | GAUC | NDCG@10 |
| :--- | :--- | :---: | :---: | :---: |
| Popularity | `long_view` | 0.5146 | 0.5103 | 0.4710 |
| LightGBM | `is_click` | 0.7695 | 0.6581 | 0.6455 |
| LightGBM | `long_view` | 0.7878 | 0.6851 | 0.6093 |
| LightGBM | `is_like` | 0.9128 | 0.6361 | 0.0786 |
| DIN | `long_view` | 0.7786 | 0.6780 | 0.5664 |
| MMOE | `is_click` | 0.7545 | 0.6491 | 0.5957 |
| MMOE | `long_view` | 0.7748 | 0.6710 | 0.5114 |
| MMOE | `is_like` | 0.8863 | 0.6086 | 0.0486 |

### Retrieval (Two-Tower + FAISS `IndexFlatIP(64)`)

- InfoNCE avg loss (`batch_size=512`, random ~6.24): 6.1374 -> 5.9307 -> 5.7016.
- Recall@200 on `test_std`: 0.40% (2,000 positives) vs 0.13% random.
- Recall@200 on `test_rand`: 0.15% (1,347 positives) vs 0.13% random.

### Classification metrics

Thresholds are fixed at `0.5` for `is_click` and `long_view`, and `0.05` for `is_like` (because `is_like` is heavily imbalanced: 1.61% positive on `test_std` and 0.56% positive on `test_rand`).

#### `test_rand` (42,598 rows)

| Model | Target | Thr | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM | `is_click` | 0.50 | 0.5322 | 0.2405 | 0.7802 | 0.3677 |
| MMOE | `is_click` | 0.50 | 0.4524 | 0.2214 | 0.8509 | 0.3514 |
| LightGBM | `long_view` | 0.50 | 0.7976 | 0.1816 | 0.3993 | 0.2496 |
| DIN | `long_view` | 0.50 | 0.7219 | 0.1636 | 0.5592 | 0.2532 |
| MMOE | `long_view` | 0.50 | 0.6980 | 0.1517 | 0.5625 | 0.2390 |
| LightGBM | `is_like` | 0.05 | 0.9299 | 0.0559 | 0.7300 | 0.1038 |
| MMOE | `is_like` | 0.05 | 0.9146 | 0.0449 | 0.7089 | 0.0845 |

#### `test_std` (6,616,146 rows)

| Model | Target | Thr | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM | `is_click` | 0.50 | 0.7130 | 0.6549 | 0.5066 | 0.5713 |
| MMOE | `is_click` | 0.50 | 0.6934 | 0.5783 | 0.6931 | 0.6305 |
| LightGBM | `long_view` | 0.50 | 0.7665 | 0.6322 | 0.2530 | 0.3614 |
| DIN | `long_view` | 0.50 | 0.7657 | 0.5750 | 0.3943 | 0.4678 |
| MMOE | `long_view` | 0.50 | 0.7592 | 0.5554 | 0.3903 | 0.4585 |
| LightGBM | `is_like` | 0.05 | 0.9437 | 0.1762 | 0.6820 | 0.2801 |
| MMOE | `is_like` | 0.05 | 0.9298 | 0.1412 | 0.6636 | 0.2329 |

#### Confusion matrices

| Split | Model | Target | Thr | TN | FP | FN | TP |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `test_std` | LightGBM | `is_click` | 0.50 | 3,452,388 | 666,560 | 1,232,075 | 1,265,123 |
| `test_std` | MMOE | `is_click` | 0.50 | 2,857,054 | 1,261,894 | 766,461 | 1,730,737 |
| `test_std` | LightGBM | `long_view` | 0.50 | 4,634,042 | 254,391 | 1,290,518 | 437,195 |
| `test_std` | DIN | `long_view` | 0.50 | 4,384,844 | 503,589 | 1,046,435 | 681,278 |
| `test_std` | MMOE | `long_view` | 0.50 | 4,348,737 | 539,696 | 1,053,388 | 674,325 |
| `test_std` | LightGBM | `is_like` | 0.05 | 6,170,854 | 338,979 | 33,804 | 72,509 |
| `test_std` | MMOE | `is_like` | 0.05 | 6,080,947 | 428,886 | 35,769 | 70,544 |
| `test_rand` | LightGBM | `is_click` | 0.50 | 16,878 | 18,294 | 1,632 | 5,794 |
| `test_rand` | MMOE | `is_click` | 0.50 | 12,951 | 22,221 | 1,107 | 6,319 |
| `test_rand` | LightGBM | `long_view` | 0.50 | 32,543 | 6,464 | 2,157 | 1,434 |
| `test_rand` | DIN | `long_view` | 0.50 | 28,744 | 10,263 | 1,583 | 2,008 |
| `test_rand` | MMOE | `long_view` | 0.50 | 27,712 | 11,295 | 1,571 | 2,020 |
| `test_rand` | LightGBM | `is_like` | 0.05 | 39,438 | 2,923 | 64 | 173 |
| `test_rand` | MMOE | `is_like` | 0.05 | 38,791 | 3,570 | 69 | 168 |

Positive base rates: `is_click` 37.74% (`test_std`) vs 17.43% (`test_rand`); `long_view` 26.11% vs 8.43%; `is_like` 1.61% vs 0.56%.

Because these models sort a feed rather than making hard binary decisions, `GAUC` and `NDCG@10` are the primary metrics. At fixed thresholds, the confusion matrices mainly show the operating-point tradeoff: LightGBM gives higher precision across targets, while DIN and MMOE capture more positives (higher recall and higher `test_std` F1 on `is_click` and `long_view`). Precision drops sharply on `test_rand` because positive rates are 2-3x lower under random exposure, and `is_like` accuracy sits above 0.91 mostly due to class imbalance.

## Notes from the runs

- Global AUC overstates ranking quality on sparse targets: `is_like` hits 0.9128 AUC on `test_std`, while per-user GAUC is 0.6361.
- Moving from `test_std` to `test_rand` drops GAUC by roughly 0.06 to 0.11 across models because of exposure bias.
- Adding `dnn_dropout=0.3`, `l2_reg_embedding=1e-3`, `lr=5e-4`, and best-epoch restore lifted `test_rand` GAUC on DIN (`0.5542 -> 0.5874`) and MMOE `is_like` (`0.5419 -> 0.5823`).
- Masking same-user and same-video off-diagonals in the Two-Tower InfoNCE batch lowered training loss from 6.79 to 5.70 (with 1,000 users, large batches contain duplicate user positives).
- Raw pandas merges OOM on Colab free tier; DuckDB joins plus 1M-row PyArrow chunks keep memory low.

## Running on Colab

1. Download KuaiRand-1K from [kuairand.com](https://kuairand.com) and convert the CSVs to Parquet.
2. Put the files in Google Drive:
   ```text
   MyDrive/KuaiRand-feed/
   ├── parquets/
   └── artifacts/
   ```
3. Run `kuairand_lightgbm.ipynb` on CPU, or `kuairand_mmoe.ipynb` on a T4 GPU (the second notebook reuses the encoded Parquets if you ran the first).
4. If `deepctr-torch` fails with a NumPy 2.x `_ARRAY_API` error, install `"numpy<2"` and restart the runtime.

## Simulation apps

Three Gradio apps in `simulation/` load your saved artifacts (set `--art-dir` or `KUAIRAND_ART_DIR` to change the folder):

- `simulation/sim_lightgbm.py`: LightGBM feed simulator (CPU).
- `simulation/sim_mmoe.py`: Two-Tower + FAISS -> MMOE simulator with live watch history.
- `simulation/sim_combined.py`: switches between LightGBM, MMOE, and side-by-side comparison on the same candidate pool.

In Colab (after mounting Drive):
```bash
!git clone https://github.com/likesh2004/short-video-feed-recommender.git
%cd short-video-feed-recommender
!pip install -q -r requirements.txt

!python simulation/sim_lightgbm.py --share
!python simulation/sim_mmoe.py --share
!python simulation/sim_combined.py --share
```

Locally:
```bash
python simulation/sim_combined.py --art-dir path/to/artifacts
```

## Limitations

- Two-Tower Recall@200 on `test_rand` is barely above random (0.15% vs 0.13%) across 158K videos after 3 epochs, so the demos mix 150 FAISS candidates with 50 popular train videos.
- KuaiRand-1K contains anonymized IDs and metadata only (no video files or thumbnails), so demos render tables.
- Good next steps: pass `categorical_feature` and past user/author/tag rates into LightGBM, train Two-Tower longer with more metadata, try PLE, and test rare signals (`is_follow`, `is_hate`) on KuaiRand-Pure.
