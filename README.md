# MetaGameBO_review

Reproduction of *MetaGameBO* (hierarchical game-theoretic meta-learning for BO):
the authors' code and a re-implementation, compared with the paper's baselines on
Forrester (Table 1) and HPOBench / NAS-Bench-201 / HPO-B (Figure 3).

## Đối chứng kernel k-DPP trong MetaGameBO

Trong k-DPP, xác suất chọn một tập tỉ lệ với định thức ma trận con của kernel. Với kernel đường chéo `K = diag(w)`, định thức chỉ là tích các trọng số của những điểm được chọn. Do đó, nếu giữ nguyên trọng số thì đưa hai điểm lại gần nhau vẫn cho cùng xác suất đồng chọn. Để đưa khoảng cách vào phép chọn, nhóm dùng `K = D S D`, với `D = diag(sqrt(w))` và `S[i,j] = exp(-||x[i] - x[j]||² / (2ℓ²))`. Với hai điểm, điểm số chưa chuẩn hóa là `w[i] w[j] (1 - S[i,j]²)`. Hai điểm càng gần nhau thì điểm số này càng giảm.

Bảng 1–2 dùng cùng bộ lấy mẫu k-DPP, tọa độ và trọng số bằng nhau. Chỉ kernel thay đổi, với `ℓ = 0.10` cho RBF. Bảng 3 kiểm tra việc đưa RBF vào khâu tính **trọng số marginal** của trainer MetaGameBO công khai trên Forrester.

### 1. Xác suất chọn cặp A–B

| Khoảng cách A–B | Kernel | Lý thuyết | Quan sát (KTC Wilson 95%) |
|---:|---|---:|---:|
| 0.40 | diagonal | 33.333% | 33.08% [32.16%, 34.01%] |
| 0.40 | rbf | 33.333% | 33.19% [32.27%, 34.12%] |
| 0.20 | diagonal | 33.333% | 33.05% [32.13%, 33.98%] |
| 0.20 | rbf | 32.924% | 32.59% [31.68%, 33.52%] |
| 0.10 | diagonal | 33.333% | 33.90% [32.98%, 34.83%] |
| 0.10 | rbf | 24.016% | 23.53% [22.71%, 24.37%] |
| 0.05 | diagonal | 33.333% | 33.65% [32.73%, 34.58%] |
| 0.05 | rbf | 9.959% | 10.10% [9.52%, 10.71%] |
| 0.01 | diagonal | 33.333% | 33.18% [32.26%, 34.11%] |
| 0.01 | rbf | 0.495% | 0.63% [0.49%, 0.81%] |

Giữ A = 0.10, C = 0.90 và thay đổi B. Mỗi hàng có 10.000 lượt chọn hai điểm. Ở khoảng cách 0.01, RBF chọn cặp A–B trong **0.63%** số lượt, so với **33.18%** của kernel đường chéo.

### 2. Độ đa dạng trên dữ liệu có cụm

| Bán kính | Chỉ số | Đường chéo | RBF | Δ RBF − đường chéo (KTC 95%) |
|---:|---|---:|---:|---:|
| 0.10 | Tỷ lệ cặp gần | 4.23% | 0.08% | -4.15 điểm % [-4.69, -3.61] |
| 0.10 | Số cụm được chọn | 2.821 | 3.248 | +0.428 [+0.399, +0.457] |
| 0.04 | Tỷ lệ cặp gần | 9.54% | 0.34% | -9.20 điểm % [-10.03, -8.36] |
| 0.04 | Số cụm được chọn | 2.817 | 3.651 | +0.834 [+0.800, +0.868] |
| 0.01 | Tỷ lệ cặp gần | 22.62% | 0.62% | -22.00 điểm % [-22.38, -21.62] |
| 0.01 | Số cụm được chọn | 2.816 | 3.963 | +1.147 [+1.128, +1.166] |

Mỗi bố trí có bốn cụm, mỗi cụm tám điểm. Mỗi điều kiện lấy 1.000 tập gồm bốn điểm, với 10 seed sinh bố trí và cùng các độ lệch được co theo bán kính. Một cặp được xem là gần khi cách nhau tối đa 0.02. Với bán kính 0.01, tỷ lệ cặp gần giảm từ **22.62% xuống 0.62%** và số cụm được đại diện tăng từ **2.816 lên 3.963**. KTC t 95% được tính trên 10 chênh lệch ghép cặp theo seed.

### 3. Ảnh hưởng của kernel RBF lên MetaGameBO

λ = 1 được chọn trên seed 0–9 theo CVaR với trọng số EI chung.
CVaR trung bình khi chọn λ: λ=0 → 10.91748, λ=0.25 → 12.43080, λ=0.5 → 11.92583, λ=1 → 9.75697.
Bảng dưới dùng 10 cặp seed kiểm chứng 50–59.

| Chỉ số ↓ | Đường chéo | RBF | Δ RBF − đường chéo (KTC 95%) | Seed RBF thấp hơn |
|---|---:|---:|---:|---:|
| CVaR₀.₈ với trọng số EI chung | 12.35064 | 10.47049 | -1.88016 [-3.44932, -0.31099] | 8/10 |
| CVaR₀.₈ do trainer báo cáo | 0.09023 | 0.07641 | -0.01382 [-0.02413, -0.00351] | 8/10 |
| Val Loss do trainer báo cáo | 0.01692 | 0.01645 | -0.00047 [-0.00295, +0.00201] | 6/10 |

Hai biến thể dùng cùng 200 task Forrester × 32 điểm, cùng khởi tạo, chia train/validation theo dòng như code công khai và huấn luyện 100 epoch với batch size 10. Nhóm nội suy ma trận tương đồng `Sλ = (1 − λ)I + λS` và giữ cách xấp xỉ xác suất biên của tác giả, tính trên cơ sở riêng của kernel RBF. Bảng báo cáo trung bình theo seed, với KTC t 95% trên các hiệu ghép cặp.

CVaR tính với cùng trọng số EI trước k-DPP cho phép chấm hai mô hình trên cùng thang đo. Mỗi task loss là trung bình Weighted BCE trên các dòng validation của task. CVaR lấy trung bình 39 task loss lớn nhất trong 200 task theo phép tính `int(200 * (1 - 0.8))` của code. Hai chỉ số do trainer báo cáo dùng trọng số sau k-DPP của từng biến thể. Val Loss của trainer còn gồm số hạng regularization. Table 1 báo cáo Average Loss **0.0183** và CVaR **0.0934** cho MetaGameBO. Đây là mốc tham chiếu cho các chỉ số trainer. [Bài báo](paper.pdf)

Trên 10 seed kiểm chứng, RBF giảm CVaR ở cả hai cách chấm. Khoảng tin cậy của chênh lệch Val Loss chứa 0. Kết luận áp dụng cho thiết lập Forrester và cách chia validation theo dòng đã thử.

### Kiểm tra kết quả

| Thí nghiệm | Mã chạy | Số liệu | W&B |
|---|---|---|---|
| Xác suất chọn cặp A–B | [Bộ chạy lấy mẫu](experiments/kdpp_phase4.py) | [Số lần chọn cặp](results/kdpp/pair_selection.csv) | Chờ cập nhật |
| Độ đa dạng trên dữ liệu có cụm | [Bộ chạy lấy mẫu](experiments/kdpp_phase4.py) | [Chỉ số theo bố trí](results/kdpp/cluster_diversity.csv) | Chờ cập nhật |
| MetaGameBO trên Forrester | [Chọn λ và kiểm chứng](experiments/kdpp_author_lambda.py) | [Điểm theo seed](results/kdpp/forrester_scores.csv) | Chờ cập nhật |

Ba CSV được trích từ các lượt chạy đã hoàn tất. [Thông tin lượt chạy và SHA-256](results/kdpp/provenance.json) ghi môi trường, commit gốc và mã nguồn đã dùng. Để dựng lại các bảng trên Ubuntu từ CSV, dùng Python 3.11:

```bash
python3.11 -m venv runs/kdpp/venv
source runs/kdpp/venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.11.4 PyYAML==6.0.2
python -m experiments.kdpp_report
```

### Chạy lại thực nghiệm

Trong cùng môi trường Python, cài thêm các thư viện cho bộ lấy mẫu và trainer:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2+cpu
python -m pip install scikit-learn==1.1.3 matplotlib==3.10.1 parameterspace==0.10.0 blackboxopt==5.0.4 tqdm==4.66.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

git clone https://github.com/Allen0497/MetaGameBO.git runs/kdpp/author
git -C runs/kdpp/author checkout --detach 489213ddcfbfe275a8b443c0d8b136ef6c36ad2c
```

Tạo dữ liệu tổng hợp theo [cấu hình lấy mẫu](configs/kdpp_phase2.yaml), chạy đủ 160.000 lượt và kiểm tra lại từ từng tập điểm đã chọn:

```bash
python -m experiments.kdpp_phase4 --output runs/kdpp/synthetic-replay
python -m experiments.kdpp_phase4 --audit runs/kdpp/synthetic-replay
python -m experiments.plot_kdpp_phase4 runs/kdpp/synthetic-replay
```

Forrester sinh dữ liệu theo seed bằng `benchmarks.forrester.make_meta_tasks`. Lệnh đầu chạy thử một cặp trên seed 50 trong một epoch. Lệnh thứ hai chạy đầy đủ 60 lượt huấn luyện trên CPU, gồm 40 lượt chọn λ và 20 lượt kiểm chứng, mỗi lượt 100 epoch. Tăng hoặc giảm `--workers` theo tài nguyên máy.

```bash
python -m experiments.kdpp_author_lambda --source runs/kdpp/author \
  --smoke --output runs/kdpp/forrester-smoke
python -m experiments.kdpp_author_lambda --source runs/kdpp/author \
  --workers 2 --output runs/kdpp/forrester-replay
```

Dựng ba bảng từ các lượt chạy mới:

```bash
python -m experiments.kdpp_export --synthetic runs/kdpp/synthetic-replay \
  --forrester runs/kdpp/forrester-replay --output runs/kdpp/replay-evidence
python -m experiments.kdpp_report --evidence runs/kdpp/replay-evidence
```

Dữ liệu thô, dự đoán và log nằm trong `runs/` sau khi chạy. W&B và bản dữ liệu hosted của phần k-DPP sẽ được cập nhật sau.

## Project layout

```
models/                     one sub-package per optimizer, with its own components
  base.py                   BaseOptimizer (box or discrete pool), History, Task, cvar
  random_search/            Random search
  gp/                       GP + Expected Improvement
  lfbo/                     LFBO + weighting.py (Eq. 3 labels/weights, shared by MALIBO/MetaGameBO)
  pfn/                      PFNs4BO wrapper; PFNs4BO/ = authors' code + pre-trained weights
  ablr/                     ABLR (meta-learned features + Bayesian linear regression)
  rgpe/                     RGPE (ranking-weighted GP ensemble)
  malibo/                   meta_net.py, training.py (meta-training loop), adapters.py, model.py
  metagamebo_remake/        game.py (CVaR leader, k-DPP follower), kdpp.py, model.py
  metagamebo_original/      model.py (wrapper); author/ = github.com/Allen0497/MetaGameBO, unchanged
benchmarks/                 forrester.py, hpobench.py (FCNet), nasbench201.py, hpob.py, common.py
  data/                     downloaded data (not in git, see below)
experiments/                analyze_<dataset>.py + common.py (parallel runner, tables, plots)
visualizer/                 plotting style and extra figures (data, training, distributions)
results/                    <dataset>_benchmark.md, <dataset>_plot.png, raw/ (per-job JSON cache)
```

`models.build(name, bounds, seed)` creates any method by its display name
(`models.METHODS`). MetaBO is not included.

## Running

```
python -m experiments.analyze_forrester        # Table 1   -> results/forrester_*
python -m experiments.analyze_hpobench         # Figure 3  -> results/hpobench_*
python -m experiments.analyze_nasbench201      #           -> results/nasbench201_*
python -m experiments.analyze_hpob             #           -> results/hpob_*
python -m experiments.author_forrester_ablation   # authors' code, flag by flag -> results/forrester_author_ablation.md
```

Every job is cached in `results/raw/<dataset>/`; an interrupted run resumes, and
`--report-only` rebuilds the table and figure. Useful options: `--seeds`,
`--methods`, `--groups` (subset of targets / search spaces), `--budget`, `--workers`.

Checkpoints (HPOBench, NAS-Bench-201, HPO-B): a running job keeps
`results/raw/<dataset>/<job>.ckpt.pkl` (state after meta-training, finished target
problems, and the BO run in progress every 5 minutes; `METAGAMEBO_CKPT_SECONDS`
changes the interval). Running the same command again continues unfinished jobs
from there; `--rerun` starts from scratch. `METAGAMEBO_RESULTS` moves the results
folder (used by `kaggle_run.py` to write straight into the Kaggle output).
`--noisy` (HPOBench, NAS-Bench-201) evaluates one random training seed per step
and scores the incumbent by its mean value; results go to `<dataset>_noisy_*`.
`--discrete` (HPO-B) chooses among the tabulated evaluations of each test dataset
instead of the surrogate, as the MALIBO / MetaGameBO code does; results go to
`hpob_discrete_*` (`--budget 105` = 5 initial points + 100 steps, the MALIBO protocol).

`DEVIATION_ANALYSIS.md` compares the paper's evaluation with this reproduction.

## Metrics

**Forrester (Table 1)** reports a classifier loss, as the authors confirmed: per
meta task `task_loss = sum_i w_i BCE(p_i, z_i) / n` on a random 20% of the pooled
reweighted meta-training samples (split by sample), `Average = mean over tasks`,
`CVaR = mean of the max(1, int(M (1 - 0.8)))` largest task losses (author
`meta_learning/trainer.py`, lines 412-432). It is not a regret and can exceed 1.
Methods without meta-training (Random, GP, LFBO, PFN) are fitted per task on the
task's training points and evaluated with their probability `P(f(x) < tau)`.
Setting: 200 tasks x 32 points, 100 epochs, batch 10 (author `run_forrester.py`).

**AutoML benchmarks (Figure 3)** report normalised simple regret over 500 steps
(mean ± s.e. over target tasks x seeds), plus CVaR0.8 of the final regret.

## Data

`benchmarks/data/` (≈ 4.3 GB):
- `fcnet/`, `nasbench201/`: Syne Tune blackbox repository
  (huggingface.co/datasets/synetune/blackbox-repository); the original HPOBench /
  NAS-Bench-201 download links are dead.
- `hpob-data/`, `saved-surrogates/`: github.com/sebastianpinedaar/hpo-data
  (HPO-B v3); `hpob_cache/` is built by `benchmarks.hpob.prepare()`.
