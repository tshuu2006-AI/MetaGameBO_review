# MetaGameBO_review

Phân tích phản biện bài báo *MetaGameBO: Hierarchical Game-Theoretic Driven Robust Meta-Learning for Bayesian Optimization* (AAAI-26). Repo gồm:
- tái lập MetaGameBO bằng mã của tác giả và một bản cài đặt lại (remake), so sánh với các baseline của bài trên Forrester (Bảng 1) và HPOBench / NAS-Bench-201 / HPO-B (Hình 3);
- ba điểm mạnh của phương pháp, có chứng minh và kiểm chứng trên nhiều seed (thư mục `positive/`);
- hai điểm yếu kèm thí nghiệm minh họa và hướng cải tiến: k-DPP có tính khoảng cách, và GU-CVaR.

[Bài báo](paper.pdf) · [W&B project](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026)

## Cài đặt

Đã thử trên Linux với Python 3.10. Mã của tác giả dùng `blackboxopt` 5.0.4, bản này cần Python < 3.12.

```bash
git clone https://github.com/tshuu2006-AI/MetaGameBO_review.git
cd MetaGameBO_review
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Mã của tác giả, PFNs4BO và dữ liệu benchmark không nằm trong repo. `kaggle_run.py --setup-only` tải chúng về và bỏ qua phần đã có:

```bash
# mã của tác giả và PFNs4BO (Forrester không cần tải dữ liệu)
python kaggle_run.py --setup-only --benchmarks forrester
# thêm dữ liệu AutoML (khoảng 4,3 GB) vào benchmarks/data/
python kaggle_run.py --setup-only --benchmarks hpobench nasbench201 hpob
```

## Chạy thử

Hai lệnh sau chạy trên CPU trong vài phút và không cần tải dữ liệu:

```bash
python -m unittest discover -s tests -t .
python -m experiments.analyze_forrester --seeds 1 --methods MALIBO "MetaGameBO (remake)"
```

Lệnh thứ hai meta-train MALIBO và MetaGameBO trên 200 task Forrester, rồi ghi bảng vào `results/forrester_benchmark.md` và hình vào `results/forrester_plot.png`.

## Chạy thí nghiệm

| Thí nghiệm | Lệnh |
|---|---|
| Bảng 1, Forrester (7 phương pháp) | `python -m experiments.analyze_forrester` |
| Hình 3, HPOBench / NAS-Bench-201 / HPO-B | `python -m experiments.analyze_hpobench`, `analyze_nasbench201`, `analyze_hpob` |
| Mã của tác giả, bật/tắt từng flag | `python -m experiments.author_forrester_ablation` |
| Ba điểm mạnh | mở `positive/strengths.ipynb` rồi chạy toàn bộ (khoảng 4 phút trên CPU) |
| Điểm yếu 1, k-DPP | `python -m experiments.kdpp_report` dựng lại bảng từ CSV; chạy lại từ đầu: xem *Chi tiết › Đối chứng k-DPP* |
| Điểm yếu 2, GU-CVaR | `python -m experiments.forrester_gradient_utility_cvar --seeds 10 --alpha 0.7 --kappa 0.5 --no-baseline` |

Kết quả nằm trong `results/`. Mỗi job được lưu ngay khi xong; chạy lại cùng lệnh sẽ tiếp tục phần còn dở. Đặt `WANDB_MODE=disabled` nếu không muốn log lên W&B.

Trên Kaggle (bật Internet), `kaggle_run.py` cài đặt, tải dữ liệu rồi chạy các benchmark trong giới hạn thời gian:

```
!git clone https://github.com/tshuu2006-AI/MetaGameBO_review.git /tmp/repo
!cd /tmp/repo && python kaggle_run.py --benchmarks nasbench201 hpob --hours 11
```

## Điểm mạnh và điểm yếu của MetaGameBO

Phần này tóm tắt đánh giá của nhóm về bài báo. Mỗi điểm đều có chứng minh hoặc thí nghiệm đi kèm trong repo.

### Điểm mạnh

Ba điểm mạnh nằm trong thư mục [`positive/`](positive):
- [`Strength_detailed.md`](positive/Strength_detailed.md): chứng minh đầy đủ và so sánh với các công trình trước;
- [`strengths.ipynb`](positive/strengths.ipynb): kiểm chứng trên nhiều setting và nhiều seed.

| | Điểm mạnh | Chứng minh | Kiểm chứng trong notebook |
|---|---|---|---|
| 1 | Meta-train theo CVaR của loss giữa các task, thay vì loss trung bình như MALIBO, ABLR, FSBO | Mệnh đề 1: CVaR là cận trên cho loss trung bình của mọi nhóm chiếm ít nhất (1 − α) số task meta-training | 26 setting × 50 seed, giữ ở 24/26. Setting gốc: loss nhóm task khó trên task test mới giảm 27 %, đổi lại loss trung bình tăng 16 % |
| 2 | Trong chế độ lồi mạnh mà bài giả thiết, trò chơi mức task (Equation 5) nhất quán với CVaR | Mệnh đề 3 (Sion's minimax theorem): cân bằng trùng nghiệm CVaR. Mệnh đề 4 (Danskin's theorem): phần mức task của Algorithm 1 là projected subgradient descent trên CVaR. Mệnh đề 5: phần θ của Theorem 1 hội tụ với tốc độ O(1/t), chặt hơn O(log t / t) | Đúng với mọi seed vì đã được chứng minh. Kiểm bằng số trên 10 setting × 20 seed: cận hội tụ đúng ở cả 200/200 lần chạy (với bước học giảm dần); cân bằng trùng nghiệm CVaR tới độ chính xác của solver |
| 3 | Bền hơn khi task mục tiêu có nhiều task khó hơn lúc meta-train (distribution shift) | Hệ quả của Mệnh đề 1 | 26 setting × 50 seed, giữ ở 24/26. Setting gốc: khi target chuyển từ toàn task điển hình sang toàn task khó, loss của mô hình CVaR tăng 0.02, loss của mô hình tối ưu trung bình (ERM) tăng 0.36 |

Phạm vi của các kết quả trên:
- Bằng chứng là về loss phân loại, chưa phải regret của Bayesian optimization.
- Điểm mạnh 2 cần top-K chính xác và bước học giảm dần.
- Điểm mạnh 3: khi tỉ lệ task khó ở target dưới điểm cắt p\* (40 % với Forrester, 65 % với Branin; lúc meta-train là 20 %), mô hình tối ưu trung bình vẫn tốt hơn.

Chạy lại: mở `positive/strengths.ipynb` bằng `.venv` của dự án và chạy toàn bộ (khoảng 4 phút trên CPU 4 luồng). Đặt `WANDB_MODE=disabled` nếu không muốn log lên W&B, và `STRENGTHS_QUICK=1` để chạy bản rút gọn.

Run trên W&B (tag `strengths`): [tổng hợp](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/1nufzhgw) · [điểm mạnh 1, setting gốc](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/m3gmfho3) · [điểm mạnh 2, setting gốc](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/jf7mywqs) · [điểm mạnh 3, setting gốc](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/u1nidepz). Mỗi run có bảng `per_seed` chứa số liệu từng seed và mục `charts` chứa hình của setting đó.

### Điểm yếu và hướng phát triển

| | Điểm yếu | Bằng chứng | Hướng phát triển |
|---|---|---|---|
| 1 | k-DPP với kernel đường chéo không đưa khoảng cách giữa các điểm vào xác suất chọn, nên không thúc đẩy chọn mẫu đa dạng | Phần *Chi tiết › Đối chứng k-DPP* bên dưới: khi hai điểm cách nhau 0,01, kernel đường chéo vẫn chọn cặp đó với xác suất 33,18 %, kernel RBF chỉ 0,63 %. Trên Forrester, kernel RBF giảm CVaR₀.₈ (cùng trọng số EI) từ 12,35064 xuống 10,47049 | Thay kernel đường chéo bằng kernel RBF, tức bổ sung độ tương đồng theo khoảng cách |
| 2 | Task-level leader chọn task chỉ theo raw loss (CVaR–KDE), không xét hướng gradient: task có loss cao vẫn có thể kéo cập nhật ngược hướng giảm loss trung bình hoặc rủi ro đuôi | Trên Forrester (2 seed), tương quan Spearman giữa raw loss lúc huấn luyện và loss held-out là −0,313 và −0,215; tập task được chọn không trùng task nào trong 40 task có loss held-out lớn nhất ([`docs/GRADIENT_UTILITY_CVAR.md`](docs/GRADIENT_UTILITY_CVAR.md), mục 5) | GU-CVaR: điểm ưu tiên S_i = L_i(1 + κA_i), với A_i là độ tương thích gradient của task với gradient trung bình và gradient đuôi (phần *Chi tiết › GU-CVaR* bên dưới). Chưa có so sánh theo cặp với CVaR–KDE |
| 3 | Khả năng tái lập (không đưa lên poster): appendix chứa siêu tham số không có, hồ sơ thí nghiệm gốc đã mất, và hai script công bố không chạy được nguyên trạng | [`docs/DEVIATION_ANALYSIS.md`](docs/DEVIATION_ANALYSIS.md), mục 6 | Các khuyến nghị ở mục 7 của `docs/DEVIATION_ANALYSIS.md` |

## Chi tiết

<details>
<summary><b>Cấu trúc thư mục</b></summary>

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
  metagamebo_remake/        game.py (CVaR / noise-aware CVaR leader, k-DPP follower), gradient_utility.py
                            (GU-CVaR leader), kdpp.py, model.py
  metagamebo_original/      model.py (wrapper); author/ = github.com/Allen0497/MetaGameBO, unchanged
benchmarks/                 forrester.py, hpobench.py (FCNet), nasbench201.py, hpob.py, common.py
  data/                     downloaded data (not in git, see below)
experiments/                analyze_<dataset>.py + common.py (parallel runner, tables, plots);
                            kdpp_*.py (k-DPP kernel study); forrester_gradient_utility_cvar.py,
                            forrester_noise_aware_cvar.py (task-selection variants)
configs/                    kdpp_phase2.yaml (k-DPP sampling study)
visualizer/                 plotting style and extra figures (data, training, distributions)
results/                    <dataset>_benchmark.md, <dataset>_plot.png, raw/ (per-job JSON cache),
                            kdpp/, forrester_gu_cvar4/, forrester_noise_aware_cvar/ (summaries, plots)
positive/                   strengths: strengths.ipynb (multi-seed checks), Strength_detailed.md (proofs)
docs/                       DEVIATION_ANALYSIS.md, GRADIENT_UTILITY_CVAR.md, NOISE_AWARE_CVAR.md
scripts/                    upload_results_wandb.py (import archived results into W&B, dry-run by default)
tests/                      unit tests (python -m unittest discover -s tests -t .)
metagamebo.ipynb, kaggle_run.py, kaggle_forrester_gu_cvar.ipynb   notebook / Kaggle entry points
```

`models.build(name, bounds, seed)` creates any method by its display name
(`models.METHODS`). MetaBO is not included.

</details>

<details>
<summary><b>Tùy chọn khi chạy, checkpoint, metric và dữ liệu</b></summary>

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

`docs/DEVIATION_ANALYSIS.md` compares the paper's evaluation with this reproduction.

#### Metrics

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

#### Data

`benchmarks/data/` (≈ 4.3 GB):
- `fcnet/`, `nasbench201/`: Syne Tune blackbox repository
  (huggingface.co/datasets/synetune/blackbox-repository); the original HPOBench /
  NAS-Bench-201 download links are dead.
- `hpob-data/`, `saved-surrogates/`: github.com/sebastianpinedaar/hpo-data
  (HPO-B v3); `hpob_cache/` is built by `benchmarks.hpob.prepare()`.

</details>

<details>
<summary><b>Đối chứng k-DPP (điểm yếu 1)</b></summary>

Kho mã của nhóm tái lập kết quả MetaGameBO trên Forrester và các bộ benchmark AutoML. Nhánh này kiểm tra liệu **đưa khoảng cách giữa các điểm vào kernel k-DPP có giúp chọn mẫu đa dạng hơn và cải thiện MetaGameBO trên Forrester** hay không. [Bài báo](paper.pdf) · [Phân tích tái lập của nhóm](docs/DEVIATION_ANALYSIS.md)

#### Hạn chế và hướng phát triển

Với kernel đường chéo, xác suất chọn một tập chỉ phụ thuộc vào trọng số của các điểm trong tập. Nếu giữ nguyên trọng số, đưa hai điểm lại gần nhau vẫn cho cùng xác suất đồng chọn. Kernel RBF bổ sung độ tương đồng theo khoảng cách. Với một cặp điểm, độ tương đồng càng cao thì định thức của cặp càng nhỏ.

#### Kết quả

##### 1. Xác suất chọn cặp A–B

Giữ A và C cố định, dịch B về phía A. Mỗi kernel lấy 10.000 mẫu ở mỗi khoảng cách. Xác suất lý thuyết của kernel đường chéo luôn là 33,333%.

| Khoảng cách A–B | Đường chéo | RBF | RBF theo lý thuyết |
|---:|---:|---:|---:|
| 0,40 | 33,08% | 33,19% | 33,333% |
| 0,20 | 33,05% | 32,59% | 32,924% |
| 0,10 | 33,90% | 23,53% | 24,016% |
| 0,05 | 33,65% | 10,10% | 9,959% |
| 0,01 | 33,18% | 0,63% | 0,495% |

[Mã lấy mẫu](experiments/kdpp_kernel_comparison.py) · [CSV số lần chọn cặp](results/kdpp/pair_selection.csv) · [Run lấy mẫu](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-0d270de783f857bf32ee?nw=9cgrrwlwmmw)

##### 2. Độ phủ trên dữ liệu có cụm

Mỗi mẫu gồm 4 điểm chọn từ 4 cụm, mỗi cụm có 8 điểm. Một cặp được tính là gần khi khoảng cách không quá 0,02. Bảng lấy trung bình trên 10 seed, với 1.000 mẫu cho mỗi điều kiện.

| Bán kính cụm | Tỷ lệ cặp gần, đường chéo → RBF | Số cụm có điểm được chọn, đường chéo → RBF |
|---:|---:|---:|
| 0,10 | 4,23% → 0,08% | 2,821 → 3,248 |
| 0,04 | 9,54% → 0,34% | 2,817 → 3,651 |
| 0,01 | 22,62% → 0,62% | 2,816 → 3,963 |

[Cấu hình lấy mẫu](configs/kdpp_phase2.yaml) · [CSV theo seed](results/kdpp/cluster_diversity.csv) · [Run lấy mẫu](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-0d270de783f857bf32ee?nw=9cgrrwlwmmw)

##### 3. MetaGameBO trên Forrester

Nhóm thay kernel trong bước tính xác suất biên của mã tác giả. Mỗi cặp chạy dùng chung dữ liệu, khởi tạo và tập validation. Nhóm chọn λ = 1 trên seed 0–9, rồi kiểm chứng trên 10 cặp seed mới, từ 50 đến 59.

| Chỉ số ↓ | Đường chéo | RBF | Chênh lệch RBF − đường chéo (khoảng tin cậy 95%) |
|---|---:|---:|---:|
| CVaR₀.₈, cùng trọng số EI | 12,35064 | 10,47049 | −1,88016 [−3,44932, −0,31099] |
| CVaR₀.₈, do trainer báo cáo | 0,09023 | 0,07641 | −0,01382 [−0,02413, −0,00351] |
| Val Loss, do trainer báo cáo | 0,01692 | 0,01645 | −0,00047 [−0,00295, +0,00201] |

RBF giảm CVaR theo cả hai cách tính trong thiết lập đã thử. Khoảng tin cậy của chênh lệch Val Loss chứa 0. CVaR với trọng số EI chung chấm hai mô hình bằng cùng trọng số trước k-DPP. Các chỉ số từ trainer dùng trọng số sau k-DPP của từng biến thể, và Val Loss còn có thành phần regularization. Để tham chiếu, Bảng 1 của bài báo ghi Average Loss là 0,0183 và CVaR là 0,0934 cho MetaGameBO.

[Mã chạy Forrester](experiments/kdpp_forrester_comparison.py) · [CSV theo seed](results/kdpp/forrester_scores.csv) · [Nguồn số liệu và môi trường](results/kdpp/provenance.json) · [20 run kiểm chứng trong mục Tổng quan](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/workspace?nw=9cgrrwlwmmw)

Bản chạy lại tải dữ liệu từ Hugging Face và tái lập đúng các chỉ số, dự đoán và log của trainer ở cả 20 lượt huấn luyện. Run tổng hợp chứa bảng đối chiếu và đường dẫn đến từng lượt chạy. [Tổng hợp lần chạy lại trên W&B](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-20f1fb40d20da5ce50dc)

#### Kiểm tra số liệu

Từ thư mục repo trên Ubuntu với Python 3.11, chạy các lệnh sau để dựng lại ba bảng đầy đủ từ CSV, gồm khoảng tin cậy và kết quả chọn λ.

```bash
python3.11 -m venv runs/kdpp/venv
source runs/kdpp/venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.11.4 PyYAML==6.0.2
python -m experiments.kdpp_report
```

W&B lưu kết quả với tag `final-kdpp`. Mục **Tổng quan** của workspace trình bày phương pháp, bảng, biểu đồ và liên kết đến từng run Forrester. Run **Tổng hợp kết quả** có Artifact chứa JSON, CSV và hình. [Workspace cuối kỳ](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/workspace?nw=9cgrrwlwmmw) · [Run tổng hợp và Artifact](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-33469cdc112b10fd1c13/artifacts?nw=9cgrrwlwmmw)

Hai script tự tải dữ liệu đầu vào công khai từ một phiên bản cố định trên Hugging Face. Các file tải về được lưu cùng kết quả của lượt chạy. [Dữ liệu đối chứng k-DPP và Forrester](https://huggingface.co/datasets/Huu-ai/metagamebo-benchmarks/tree/60e9d7b987b864716990b8438e1782303d4cd1ac/kdpp)

<details>
<summary>Chạy lại thí nghiệm trên CPU</summary>

Trong môi trường Python ở trên, cài thêm thư viện và lấy đúng phiên bản mã tác giả.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2+cpu
python -m pip install scikit-learn==1.1.3 matplotlib==3.10.1 parameterspace==0.10.0 blackboxopt==5.0.4 tqdm==4.66.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone https://github.com/Allen0497/MetaGameBO.git runs/kdpp/author
git -C runs/kdpp/author checkout --detach 489213ddcfbfe275a8b443c0d8b136ef6c36ad2c
```

**Lấy mẫu tổng hợp.** Script tải `kdpp/kernel/candidates.csv` và thực hiện 160.000 lượt lấy mẫu.

```bash
python -m experiments.kdpp_kernel_comparison --output runs/kdpp/synthetic-replay
python -m experiments.kdpp_kernel_comparison --audit runs/kdpp/synthetic-replay
python -m experiments.plot_kdpp_kernel_comparison runs/kdpp/synthetic-replay
```

**Forrester.** Script tải `data.npz` từ `kdpp/forrester/seed-50/` đến `seed-59/`. Mỗi file có 200 task × 32 điểm và được dùng chung cho hai kernel. Lệnh đầu tải seed 50 và chạy thử một cặp trong một epoch. Lệnh thứ hai tải đủ 10 seed và chạy 20 lượt huấn luyện, mỗi lượt 100 epoch, với λ = 1 đã chọn trước đó.

```bash
python -m experiments.kdpp_forrester_comparison --source runs/kdpp/author \
  --smoke --output runs/kdpp/forrester-smoke
python -m experiments.kdpp_forrester_comparison --source runs/kdpp/author \
  --confirmation-only --workers 2 --output runs/kdpp/forrester-confirmation
```

Bảng và chênh lệch theo cặp nằm trong `confirmation/summary.json` và `confirmation/paired_differences.csv` của thư mục kết quả. Để dựng lại cả bảng chọn λ, chạy chế độ đầy đủ. Chế độ này sinh cục bộ dữ liệu thăm dò seed 0–9 và tải dữ liệu kiểm chứng seed 50–59 từ Hugging Face.

```bash
python -m experiments.kdpp_forrester_comparison --source runs/kdpp/author \
  --workers 2 --output runs/kdpp/forrester-replay
```

**Dựng bảng từ kết quả mới.** Dữ liệu thô, dự đoán và log được lưu trong `runs/`.

```bash
python -m experiments.kdpp_export --synthetic runs/kdpp/synthetic-replay \
  --forrester runs/kdpp/forrester-replay --output runs/kdpp/replay-evidence
python -m experiments.kdpp_report --evidence runs/kdpp/replay-evidence
```

</details>

</details>

<details>
<summary><b>GU-CVaR và Noise-Aware CVaR (điểm yếu 2)</b></summary>

#### Động lực và phương pháp

Trong bài báo MetaGameBO, Task-Level Leader tính loss của từng task, ước lượng ngưỡng phân vị bằng Gaussian KDE và chọn các task có loss cao hơn hoặc bằng ngưỡng. Loss cao thể hiện độ khó tại thời điểm đánh giá, nhưng chưa cho biết gradient của task có hỗ trợ giảm loss trung bình và rủi ro đuôi hay không. Nhóm đề xuất **Dual-Metric Gradient-Utility-Aware CVaR (GU-CVaR)** để đưa mức độ tương thích gradient vào điểm ưu tiên task.

Phần cải tiến được triển khai trên **MetaGameBO Remake** với bộ chọn CVaR–KDE theo mô tả trong bài báo. Mã tác giả được phát hành dùng cách sắp xếp loss và lấy các task ở đuôi. Vì vậy, kết quả GU-CVaR cần được đối chiếu với baseline Remake có cùng giao thức thực nghiệm.

Với loss $L_i$ và gradient theo task $g_i$, nhóm xây dựng hai gradient tham chiếu trên dữ liệu training:

$$
g_{\mathrm{avg}}=\frac{1}{M}\sum_{i=1}^{M}g_i,
\qquad
g_{\mathrm{tail}}=\sum_{i=1}^{M}q_i g_i.
$$

Trong đó $q_i$ là trọng số của CVaR thực nghiệm ở mức $\alpha$, có xử lý tail mass phân số và chia đều phần khối lượng còn lại giữa các loss đồng hạng ở biên. Điểm ưu tiên được tính bằng:

$$
A_i=\min\!\left(
\frac{\langle g_i,g_{\mathrm{avg}}\rangle}{\|g_i\|\|g_{\mathrm{avg}}\|+\varepsilon},
\frac{\langle g_i,g_{\mathrm{tail}}\rangle}{\|g_i\|\|g_{\mathrm{tail}}\|+\varepsilon}
\right),
\qquad
S_i=L_i(1+\kappa A_i).
$$

Gradient có tích vô hướng dương với cả hai gradient tham chiếu tạo hướng giảm chung theo xấp xỉ Taylor bậc nhất tại điểm khả vi. Giá trị nhỏ nhất của hai cosine làm giảm ưu tiên của task xung đột với một trong hai mục tiêu. Khi $\kappa=0$, điểm ưu tiên trở về raw loss. Với loss không âm và $0\le\kappa\le1$, ta có $(1-\kappa)L_i\le S_i\le(1+\kappa)L_i$.

Leader đưa $S_i$ vào bộ chọn Gaussian KDE để lấy tập chỉ số task. Follower tiếp tục tối ưu loss gốc trên các task được chọn bằng k-DPP đường chéo và cập nhật trọng số mẫu theo cơ chế của Remake. Phần cải tiến này tập trung vào tín hiệu chọn task.

Implementation dùng gradient analytical theo trọng số và bias của lớp phân loại chung cuối cùng `mean(phi)`. Feature được lấy từ lượt forward tính loss sẵn có. Alignment được tính mỗi 10 bước sau 50 bước warm-up, rồi lưu cache để sử dụng cùng raw loss mới ở các bước xen giữa. Công thức gradient của head đã được đối chiếu với PyTorch autograd; nhánh $\kappa=0$ đã được kiểm tra tương đương baseline qua các mốc 1, 10 và 50 bước.

[Mã Leader GU-CVaR](models/metagamebo_remake/gradient_utility.py) · [Kiểm thử](tests/test_gradient_utility_cvar.py) · [Phân tích toán học và giới hạn](docs/GRADIENT_UTILITY_CVAR.md)

#### Kết quả Forrester — `forrester_gu_cvar4`

Kết quả dưới đây được tổng hợp lại từ 10 file JSON theo seed của run `forrester_gu_cvar4`; bảng tóm tắt nằm trong `results/forrester_gu_cvar4/summary/`. **Run này dùng $\alpha=0{,}7$ cho cả training và evaluation**, với $\kappa=0{,}5$, raw task loss, alignment interval 10 và warm-up 50. Mỗi seed dùng 200 source task × 32 observation, 2.000 bước Adam, learning rate 0,001, log mỗi 50 bước, CPU và BO budget 0.

| Chỉ số | Trung bình ± sai số chuẩn, seed 0–9 |
|---|---:|
| Held-out Average Task Loss ↓ | 0,672050 ± 0,007561 |
| Held-out CVaR₀.₇ ↓ | 0,929742 ± 0,014800 |
| Thời gian huấn luyện mỗi seed | 160,921 ± 3,049 giây |
| Thời gian tính alignment mỗi seed | 0,347 ± 0,008 giây |

Thời gian tính alignment chiếm khoảng 0,215% tổng thời gian huấn luyện trong các run đã lưu. Con số này đo riêng phần tính gradient và cosine phục vụ alignment. Bộ kết quả chạy với baseline bị tắt, nên chưa có paired comparison để xác nhận GU-CVaR cải thiện đồng thời hai metric so với CVaR–KDE.

Giao thức đánh giá hiện tại chia theo dòng sau khi LFBO nhân bản mẫu, nên cùng một observation có thể xuất hiện ở cả training và held-out. Gradient lớp cuối là proxy cho gradient toàn mạng; cache có thể lỗi thời khi mô hình thay đổi. Các kết quả cần được đọc trong phạm vi giao thức Forrester này.

[Cấu hình run](results/forrester_gu_cvar4/configs/experiment_config.json) · [CSV theo seed](results/forrester_gu_cvar4/summary/forrester_gu_cvar_per_seed.csv) · [Bảng tổng hợp](results/forrester_gu_cvar4/summary/forrester_gu_cvar_summary.csv) · [Trạng thái baseline](results/forrester_gu_cvar4/summary/baseline_compatibility_audit.json)

![Đường cong huấn luyện và held-out của GU-CVaR trên Forrester, alpha 0.7](results/forrester_gu_cvar4/plots/forrester_gu_cvar_training_curves.png)

[Biểu đồ gradient alignment và task selection](results/forrester_gu_cvar4/plots/forrester_gu_cvar_gradient_alignment.png)

#### Chạy lại GU-CVaR trên Forrester

Import [notebook Kaggle](kaggle_forrester_gu_cvar.ipynb) và thêm repository này (hoặc một ZIP chứa `benchmarks/`, `models/`, `experiments/`) vào Kaggle Input, đặt `SEEDS = 10` và `ALPHA = 0.7` để dùng cấu hình của bộ kết quả trên. Runner chuyên biệt chỉ lên lịch GU-CVaR trên Forrester, lưu từng seed và hỗ trợ tiếp tục khi metadata khớp.

Từ thư mục gốc repository:

```bash
python -m experiments.forrester_gradient_utility_cvar \
  --seeds 10 --iterations 2000 --alpha 0.7 --kappa 0.5 \
  --alignment-interval 10 --warmup 50 --gradient-mode last_layer \
  --no-baseline --resume --output results/forrester_gu_cvar_replay
```

Các lựa chọn siêu tham số và 10 seed này thuộc đánh giá thăm dò. Để định lượng mức cải thiện, cần baseline CVaR–KDE có cùng alpha, dữ liệu, split, khởi tạo, ngân sách huấn luyện và định nghĩa metric.

#### Biến thể Noise-Aware CVaR

Một hướng khác cho leader dùng EMA của loss từng task (N1, Stable CVaR) hoặc EMA trừ một phạt độ biến động (N2, Noise-Aware CVaR) thay cho raw loss, follower giữ nguyên. Kết quả hiện có là 2 seed, chưa có baseline ghép cặp, nên chỉ mang tính thăm dò. [Mã](models/metagamebo_remake/game.py) (`NoiseAwareCVaRTasks`) · [Runner](experiments/forrester_noise_aware_cvar.py) · [Kiểm thử](tests/test_noise_aware_cvar.py) · [Công thức, kết quả và giới hạn](docs/NOISE_AWARE_CVAR.md) · [Tóm tắt kết quả](results/forrester_noise_aware_cvar/summary)

</details>
