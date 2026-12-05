# MetaGameBO · Đối chứng k-DPP

Kho mã của nhóm tái lập kết quả MetaGameBO trên Forrester và các bộ benchmark AutoML. Nhánh này kiểm tra liệu **đưa khoảng cách giữa các điểm vào kernel k-DPP có giúp chọn mẫu đa dạng hơn và cải thiện MetaGameBO trên Forrester** hay không. [Bài báo](paper.pdf) · [Phân tích tái lập của nhóm](DEVIATION_ANALYSIS.md)

## Hạn chế và hướng phát triển

Với kernel đường chéo, xác suất chọn một tập chỉ phụ thuộc vào trọng số của các điểm trong tập. Nếu giữ nguyên trọng số, đưa hai điểm lại gần nhau vẫn cho cùng xác suất đồng chọn. Kernel RBF bổ sung độ tương đồng theo khoảng cách. Với một cặp điểm, độ tương đồng càng cao thì định thức của cặp càng nhỏ.

## Kết quả

### 1. Xác suất chọn cặp A–B

Giữ A và C cố định, dịch B về phía A. Mỗi kernel lấy 10.000 mẫu ở mỗi khoảng cách. Xác suất lý thuyết của kernel đường chéo luôn là 33,333%.

| Khoảng cách A–B | Đường chéo | RBF | RBF theo lý thuyết |
|---:|---:|---:|---:|
| 0,40 | 33,08% | 33,19% | 33,333% |
| 0,20 | 33,05% | 32,59% | 32,924% |
| 0,10 | 33,90% | 23,53% | 24,016% |
| 0,05 | 33,65% | 10,10% | 9,959% |
| 0,01 | 33,18% | 0,63% | 0,495% |

[Mã lấy mẫu](experiments/kdpp_kernel_comparison.py) · [CSV số lần chọn cặp](results/kdpp/pair_selection.csv) · [Run lấy mẫu](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-0d270de783f857bf32ee?nw=9cgrrwlwmmw)

### 2. Độ phủ trên dữ liệu có cụm

Mỗi mẫu gồm 4 điểm chọn từ 4 cụm, mỗi cụm có 8 điểm. Một cặp được tính là gần khi khoảng cách không quá 0,02. Bảng lấy trung bình trên 10 seed, với 1.000 mẫu cho mỗi điều kiện.

| Bán kính cụm | Tỷ lệ cặp gần, đường chéo → RBF | Số cụm có điểm được chọn, đường chéo → RBF |
|---:|---:|---:|
| 0,10 | 4,23% → 0,08% | 2,821 → 3,248 |
| 0,04 | 9,54% → 0,34% | 2,817 → 3,651 |
| 0,01 | 22,62% → 0,62% | 2,816 → 3,963 |

[Cấu hình lấy mẫu](configs/kdpp_phase2.yaml) · [CSV theo seed](results/kdpp/cluster_diversity.csv) · [Run lấy mẫu](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-0d270de783f857bf32ee?nw=9cgrrwlwmmw)

### 3. MetaGameBO trên Forrester

Nhóm thay kernel trong bước tính xác suất biên của mã tác giả. Mỗi cặp chạy dùng chung dữ liệu, khởi tạo và tập validation. Nhóm chọn λ = 1 trên seed 0–9, rồi kiểm chứng trên 10 cặp seed mới, từ 50 đến 59.

| Chỉ số ↓ | Đường chéo | RBF | Chênh lệch RBF − đường chéo (khoảng tin cậy 95%) |
|---|---:|---:|---:|
| CVaR₀.₈, cùng trọng số EI | 12,35064 | 10,47049 | −1,88016 [−3,44932, −0,31099] |
| CVaR₀.₈, do trainer báo cáo | 0,09023 | 0,07641 | −0,01382 [−0,02413, −0,00351] |
| Val Loss, do trainer báo cáo | 0,01692 | 0,01645 | −0,00047 [−0,00295, +0,00201] |

RBF giảm CVaR theo cả hai cách tính trong thiết lập đã thử. Khoảng tin cậy của chênh lệch Val Loss chứa 0. CVaR với trọng số EI chung chấm hai mô hình bằng cùng trọng số trước k-DPP. Các chỉ số từ trainer dùng trọng số sau k-DPP của từng biến thể, và Val Loss còn có thành phần regularization. Để tham chiếu, Bảng 1 của bài báo ghi Average Loss là 0,0183 và CVaR là 0,0934 cho MetaGameBO.

[Mã chạy Forrester](experiments/kdpp_forrester_comparison.py) · [CSV theo seed](results/kdpp/forrester_scores.csv) · [Nguồn số liệu và môi trường](results/kdpp/provenance.json) · [20 run kiểm chứng trong mục Tổng quan](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/workspace?nw=9cgrrwlwmmw)

## Kiểm tra số liệu

Từ thư mục repo trên Ubuntu với Python 3.11, chạy các lệnh sau để dựng lại ba bảng đầy đủ từ CSV, gồm khoảng tin cậy và kết quả chọn λ.

```bash
python3.11 -m venv runs/kdpp/venv
source runs/kdpp/venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.11.4 PyYAML==6.0.2
python -m experiments.kdpp_report
```

W&B lưu kết quả với tag `final-kdpp`. Mục **Tổng quan** của workspace trình bày phương pháp, bảng, biểu đồ và liên kết đến từng run Forrester. Run **Tổng hợp kết quả** có Artifact chứa JSON, CSV và hình. [Workspace cuối kỳ](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/workspace?nw=9cgrrwlwmmw) · [Run tổng hợp và Artifact](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-33469cdc112b10fd1c13/artifacts?nw=9cgrrwlwmmw)

Bộ dữ liệu đầu vào được sinh theo seed. Bản dữ liệu công khai đang chờ cập nhật.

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

**Lấy mẫu tổng hợp.** Chạy và kiểm tra lại 160.000 lượt lấy mẫu.

```bash
python -m experiments.kdpp_kernel_comparison --output runs/kdpp/synthetic-replay
python -m experiments.kdpp_kernel_comparison --audit runs/kdpp/synthetic-replay
python -m experiments.plot_kdpp_kernel_comparison runs/kdpp/synthetic-replay
```

**Forrester.** Dữ liệu được sinh theo seed, với 200 task × 32 điểm. Lệnh đầu chạy thử một cặp trong một epoch. Lệnh sau chạy 60 lượt huấn luyện, mỗi lượt 100 epoch.

```bash
python -m experiments.kdpp_forrester_comparison --source runs/kdpp/author \
  --smoke --output runs/kdpp/forrester-smoke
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

## Cải tiến Task-Level Leader từ CVaR sang GU-CVaR

### Động lực và phương pháp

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

### Kết quả Forrester — `forrester_gu_cvar4`

Kết quả dưới đây được tổng hợp lại từ 10 file JSON theo seed trong archive `forrester_gu_cvar4.zip`. **Run này dùng $\alpha=0{,}7$ cho cả training và evaluation**, với $\kappa=0{,}5$, raw task loss, alignment interval 10 và warm-up 50. Mỗi seed dùng 200 source task × 32 observation, 2.000 bước Adam, learning rate 0,001, log mỗi 50 bước, CPU và BO budget 0.

| Chỉ số | Trung bình ± sai số chuẩn, seed 0–9 |
|---|---:|
| Held-out Average Task Loss ↓ | 0,672050 ± 0,007561 |
| Held-out CVaR₀.₇ ↓ | 0,929742 ± 0,014800 |
| Thời gian huấn luyện mỗi seed | 160,921 ± 3,049 giây |
| Thời gian tính alignment mỗi seed | 0,347 ± 0,008 giây |

Thời gian tính alignment chiếm khoảng 0,215% tổng thời gian huấn luyện trong các run đã lưu. Con số này đo riêng phần tính gradient và cosine phục vụ alignment. Bộ kết quả chạy với baseline bị tắt, nên chưa có paired comparison để xác nhận GU-CVaR cải thiện đồng thời hai metric so với CVaR–KDE.

Giao thức đánh giá hiện tại chia theo dòng sau khi LFBO nhân bản mẫu, nên cùng một observation có thể xuất hiện ở cả training và held-out. Gradient lớp cuối là proxy cho gradient toàn mạng; cache có thể lỗi thời khi mô hình thay đổi. Các kết quả cần được đọc trong phạm vi giao thức Forrester này.

[Cấu hình run](results/forrester_gu_cvar4/configs/experiment_config.json) · [CSV theo seed](results/forrester_gu_cvar4/summary/forrester_gu_cvar_per_seed.csv) · [Bảng tổng hợp](results/forrester_gu_cvar4/summary/forrester_gu_cvar_summary.csv) · [Runtime](results/forrester_gu_cvar4/summary/forrester_gu_cvar_runtime.md) · [Trạng thái baseline](results/forrester_gu_cvar4/summary/baseline_compatibility_audit.json)

![Đường cong huấn luyện và held-out của GU-CVaR trên Forrester, alpha 0.7](results/forrester_gu_cvar4/plots/forrester_gu_cvar_training_curves.png)

[Biểu đồ gradient alignment và task selection](results/forrester_gu_cvar4/plots/forrester_gu_cvar_gradient_alignment.png)

### Chạy lại GU-CVaR trên Forrester

Import [notebook Kaggle](kaggle_forrester_gu_cvar.ipynb), đặt `SEEDS = 10` và `ALPHA = 0.7` để dùng cấu hình của bộ kết quả trên. Runner chuyên biệt chỉ lên lịch GU-CVaR trên Forrester, lưu từng seed và hỗ trợ tiếp tục khi metadata khớp.

Từ thư mục gốc repository:

```bash
python -m experiments.forrester_gradient_utility_cvar \
  --seeds 10 --iterations 2000 --alpha 0.7 --kappa 0.5 \
  --alignment-interval 10 --warmup 50 --gradient-mode last_layer \
  --no-baseline --resume --output results/forrester_gu_cvar_replay
```

Các lựa chọn siêu tham số và 10 seed này thuộc đánh giá thăm dò. Để định lượng mức cải thiện, cần baseline CVaR–KDE có cùng alpha, dữ liệu, split, khởi tạo, ngân sách huấn luyện và định nghĩa metric.

## Thực nghiệm chung của nhóm

Các thực nghiệm Forrester, HPOBench, NAS-Bench-201 và HPO-B có thể chạy qua [notebook](metagamebo.ipynb) hoặc [script Kaggle](kaggle_run.py). Với Forrester, nhóm đánh giá classifier loss và CVaR trên task loss. Với các benchmark AutoML, nhóm đánh giá normalized regret. [Hướng dẫn trên nhánh Kaggle](https://github.com/tshuu2006-AI/MetaGameBO_review/tree/kaggle#running)
