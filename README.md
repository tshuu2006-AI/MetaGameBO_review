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

Bản chạy lại tải dữ liệu từ Hugging Face và tái lập đúng các chỉ số, dự đoán và log của trainer ở cả 20 lượt huấn luyện. Run tổng hợp chứa bảng đối chiếu và đường dẫn đến từng lượt chạy. [Tổng hợp lần chạy lại trên W&B](https://forge.coreweave.com/wandb/phuochcmusfit-university-of-science-hcm-vnu/metagamebo-midterm-2026/runs/kdpp-20f1fb40d20da5ce50dc)

## Kiểm tra số liệu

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

## Thực nghiệm chung của nhóm

Các thực nghiệm Forrester, HPOBench, NAS-Bench-201 và HPO-B có thể chạy qua [notebook](metagamebo.ipynb) hoặc [script Kaggle](kaggle_run.py). Với Forrester, nhóm đánh giá classifier loss và CVaR trên task loss. Với các benchmark AutoML, nhóm đánh giá normalized regret. [Hướng dẫn trên nhánh Kaggle](https://github.com/tshuu2006-AI/MetaGameBO_review/tree/kaggle#running)
