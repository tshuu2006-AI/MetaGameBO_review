# Chạy pipeline và lấy kết quả mới

Dataset đã được kiểm tra tại `dataset/`; `benchmarks/data/` là Windows junction
trỏ đến đó. Không đổi tên hoặc xóa `dataset/` khi đang chạy.
Hai đường dẫn này cùng trỏ đến một bản dữ liệu, không nhân đôi dung lượng.

## 1. Mở PowerShell tại thư mục project

```powershell
Set-Location D:\24TNT1\HK5\ML\Final
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
```

Môi trường `.venv` hiện tại đã được cài các dependencies cần thiết. Nếu dùng máy
khác, cài Python 3.11, tạo `.venv`, rồi chạy:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu vừa clone lại repo, dữ liệu và junction không được đưa lên Git. Copy dataset
vào `dataset/`, rồi tạo liên kết khi `benchmarks/data/` chưa tồn tại:

```powershell
New-Item -ItemType Junction -Path benchmarks\data -Target "$PWD\dataset"
```

## 2. Kiểm tra dữ liệu và chạy thử

```powershell
.\.venv\Scripts\python.exe scripts/verify_datasets.py --smoke
```

Script nạp FCNet/NAS bằng loader gốc, đối chiếu compact cache với raw evaluations,
kiểm tra shape/finite toàn bộ cache HPO-B và gọi mọi target surrogate.
Smoke test chạy MALIBO/PFN với 8 evaluations trên một target cho mỗi setting:
HPOBench, NASBench201, HPO-B discrete và HPO-B continuous. Ngân sách train được
giảm riêng cho smoke test; không đưa các con số smoke vào bảng kết quả chính.

Đầu ra: `results/data-validation/validation.json` và các `*_smoke.png`.

## 3. Chạy bộ kết quả chính

Chọn một output riêng để tránh dùng nhầm cache kết quả cũ:

```powershell
$env:METAGAMEBO_RESULTS = "$PWD\results\paper_run"
```

Chạy lần lượt ba lệnh sau. Mặc định mỗi benchmark chạy đủ 9 thuật toán.
Không truyền `--groups` để bỏ sót target/search space.

```powershell
.\.venv\Scripts\python.exe -m experiments.analyze_hpobench --seeds 5 --budget 500 --workers 2 --gpu-workers 1
.\.venv\Scripts\python.exe -m experiments.analyze_nasbench201 --seeds 5 --budget 500 --workers 2 --gpu-workers 1
.\.venv\Scripts\python.exe -m experiments.analyze_hpob --discrete --seeds 5 --budget 105 --workers 2 --gpu-workers 1
```

Đây là protocol noise-free: HPOBench/NAS dùng objective trung bình các training
seeds. HPO-B discrete dùng 5 điểm khởi tạo cố định và thêm 100 evaluations.
Không thêm `--noisy` hoặc bỏ `--discrete` khi muốn giữ cùng protocol này.
Nếu cần thí nghiệm HPO-B continuous, chạy riêng không có `--discrete`; kết quả
sẽ mang tên `hpob` thay cho `hpob_discrete`.

Số job kỳ vọng: HPOBench **180**, NASBench201 **135**, HPO-B discrete **720**.
HPO-B có 16 search spaces, tổng cộng 86 target tasks; một job có thể chứa nhiều
target. `--seeds 5` ở HPO-B tương ứng `test0` đến `test4`, không tăng quá 5.
Môi trường torch hiện tại là CPU; tên `--gpu-workers` chỉ là pool riêng cho PFN,
không có nghĩa máy đang dùng GPU. Chạy đầy đủ có thể mất nhiều thời gian.

Mở PowerShell khác hoặc mở lại phiên mới thì đặt lại `PYTHONUTF8`,
`OMP_NUM_THREADS` và `METAGAMEBO_RESULTS` giống trên.

## 4. Forrester Table 1 nếu báo cáo cần

```powershell
.\.venv\Scripts\python.exe -m experiments.analyze_forrester --seeds 10 --workers 2
```

Đây là 70 jobs của 7 phương pháp theo script gốc, đo weighted BCE/CVaR trên
held-out samples của meta tasks. Không so sánh các số này trực tiếp với regret
của ba benchmark trên. PFN tại Table 1 dùng đường compatibility theo context;
đây không phải checkpoint PFNs4BO pretrained. Smoke Forrester đủ 9 thuật toán
ở `scripts/verify_integration.py` chỉ là kiểm tra tích hợp, không thay Table 1.

## 5. Nếu bị ngắt hoặc cần vẽ lại

Chạy lại đúng các lệnh, cùng output/seed/budget: job đã hoàn thành được tái sử
dụng; HPO/NAS có checkpoint cho job chưa xong. Không thêm `--rerun` khi resume.
Thêm `--rerun` chỉ khi chủ động muốn chạy lại từ đầu.

Dựng lại báo cáo HPO/NAS từ các JSON hoàn tất, không train lại:

```powershell
.\.venv\Scripts\python.exe -m experiments.analyze_hpobench --report-only --budget 500
.\.venv\Scripts\python.exe -m experiments.analyze_nasbench201 --report-only --budget 500
.\.venv\Scripts\python.exe -m experiments.analyze_hpob --discrete --report-only --budget 105
```

Worker gốc bắt lỗi từng job rồi tiếp tục. Vì vậy lệnh kết thúc không đồng nghĩa
toàn bộ job thành công. Kiểm tra trước khi lấy kết quả:

```powershell
.\.venv\Scripts\python.exe scripts/audit_results.py --results results\paper_run
```

Nếu có chạy thêm Table 1 Forrester:

```powershell
.\.venv\Scripts\python.exe scripts/audit_results.py --results results\paper_run --include-forrester
```

Chỉ coi là đủ khi audit báo `PASS`. Nếu báo missing/invalid, xem `audit.json`
và JSON job tương ứng; chạy lại lệnh benchmark đó sẽ thử lại các job có lỗi.

## 6. File để gửi/đưa vào báo cáo

Trong `results/paper_run/`:

- `hpobench_benchmark.md`, `nasbench201_benchmark.md`, `hpob_discrete_benchmark.md`:
  mean regret ± standard error tại các mốc, CVaR final.
- `hpobench_plot.png`, `nasbench201_plot.png`, `hpob_discrete_plot.png`:
  biểu đồ chính; `*_plot_variants.png` chứa mean/median/geometric mean.
- `forrester_benchmark.md`, `forrester_plot.png` nếu chạy Table 1.
- `raw/`: JSON từng job, là dữ liệu gốc để kiểm tra và vẽ lại.
- `audit.json` và `results/data-validation/validation.json`: bằng chứng đủ job
  và dữ liệu đã được kiểm tra.

Không đưa `reference_results/`, `results/reference-reports/`, smoke hoặc validation
curves vào kết quả chính. Không chép JSON MALIBO/PFN cũ vào `paper_run/raw/`.
Dataset 4,6 GB và các output đã được `.gitignore` loại khỏi source để push.
