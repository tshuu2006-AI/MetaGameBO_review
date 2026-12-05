# Forrester: đồng nhất thí nghiệm MetaGameBO trên 10 seed

## Phạm vi và kết quả audit

Đợt này chỉ tổ chức thí nghiệm, không tạo V3, không tuning và không thay đổi
KL-DRO policy, residual network, embedding, Adam/LR, loss, labeling, k-DPP,
sample updates hoặc target adapter. Không chạy Original hay baseline ngoài họ
Remake. Forrester được sinh bằng code; không tải dataset AutoML.

Đã kiểm tra source hiện tại, các báo cáo trong repo và ba archive:

- `D:/24TNT1/HK5/ML/results.zip`;
- `D:/24TNT1/HK5/ML/results version 2.zip`;
- `D:/24TNT1/HK5/ML/result version 2.1.zip`.

Danh sách 10 seed **0–9 đã được xác minh từ JSON**, không phải một danh sách
tự đặt mới. Lưu ý archive `results.zip` ở thư mục ML và archive cũ cùng tên
trong Downloads là hai nguồn khác nhau. Display name `MetaGameBO (remake)`
không đủ để nhận diện selector: có JSON mang tên đó dưới thư mục KL-DRO.
Không tự gán chúng thành kết quả baseline CVaR.

Các file được nêu nhưng chưa tìm thấy trong workspace/nguồn đã kiểm tra gồm
`forrester_remake_ablation.md`, `forrester_author_ablation.md`,
`forrester_plot.webp`, và `De_xuat_cai_tien_CVaR_KDE_sang_KL_DRO_V2.md`.
Không suy ra các cấu hình chưa xác minh từ những tên file này.
`Điểm yếu khắc phục.md` là tài liệu đề xuất đã được đọc trong công việc trước;
nó không thay thế metadata của một run.

Source trong hai ZIP V2/V2.1 trùng source thuật toán trước thay đổi tổ chức này.
Đã xác minh cả digest source của runner cũ và các file architecture, weighting,
follower, benchmark. JSON của run cũ phải có đúng 2.000 bước, log đầy đủ,
metric cuối hợp lệ và cấu hình tương thích mới được nhập. Không execute mã
trong ZIP và không load pickle/checkpoint từ ZIP để xác minh kết quả.

Có **bốn kết quả controlled có thể tái sử dụng**, đều ở seed 0:

| ID | Policy thực tế | Held-out Avg | Held-out CVaR0.8 |
|---|---|---:|---:|
| A | Remake CVaR-KDE | 0.6517633749 | 0.9103588304 |
| E | KL-DRO V1 | 0.6668187959 | 0.9427464628 |
| I20 | V2, T_end=0.75, mix=0.20, ESS on | 0.6731592006 | 0.9492977265 |
| I21 | V2.1, T_end=0.25, mix=0.05, ESS on | 0.6713882863 | 0.9554643465 |

Đây là dữ liệu đã có, không phải kết quả 10 seed mới. Các bản sao trong hai ZIP
được deduplicate. F/G/H/B trong archive vẫn được kiểm kê nhưng không đưa vào
nhóm chính. Mười JSON lịch sử thiếu metadata đầy đủ được giữ làm tham chiếu,
không dùng để skip các run controlled hay historical mới. Inventory JSON ghi
archive, entry, quyết định và lý do từ chối. Vì vậy controlled còn **36 run**;
historical cần **40 run** nếu chạy đủ nhóm chính.

## Điều kiện giữ nguyên

Cấu hình chính: 200 task × 32 quan sát gốc = 6.400; 2.000 bước full-batch;
LFBO labeling; weighted BCE; log mỗi 50 bước và bước cuối. Thông số lấy từ
implementation hiện tại: Adam LR=0.001; hidden=64, layers=5, features=50,
embedding noise=0.1; embedding regularization=0.1; gamma=1/3;
k-DPP frac=0.4, eta=0.1, importance correction bật; dtype=float64.
Baseline local: tối đa 2.000 bước, patience=100, tolerance=1e-6.

Controlled giữ gradient clip=1 như runner V2 đã dùng. Historical tắt clipping
như cấu hình cũ. Mỗi protocol áp dụng đồng nhất các giá trị này giữa các variant.
Không đưa best iteration thay cho final metric. Initialization/dataset/split
được fingerprint theo seed; paired comparison từ chối các cặp khác hash.
Đối với run nhập cũ, các hash được dựng lại từ seed và source deterministic đã
kiểm chứng; provenance nói rõ điều này, không giả vờ archive từng chứa hash đó.
Không đảm bảo replay bitwise giữa các version PyTorch/hardware.

## Hai protocol, hai bảng riêng

**Historical**: pooled LFBO rows được random hold-out 20%; có thể trùng original
observation giữa train và validation do LFBO nhân bản. Đây là hạn chế của giao
thức lịch sử. Cả CVaR và mọi KL-DRO trong suite này dùng chính split row-level
đó. Cơ chế `historical` cũ trong runner V2 chỉ giữ row split cho A nhưng vẫn
group cho KL-DRO; suite mới dùng `split_mode` rõ ràng để tránh điều đó.

**Controlled**: split theo observation ID, cùng mask cho mọi variant trong seed;
không observation nào xuất hiện ở cả hai phía. Với 32 observation/task, quy tắc
floor hiện có chọn 6 held-out observation/task, tức **18.75% observation gốc**,
không phải đúng 20%. Giữ quy tắc này để không thay kết quả V2 đã đo. Giá trị
`val_frac=0.2` là tỷ lệ cấu hình; tỷ lệ thực tế được ghi trong episode metadata.
Không đổi split để làm metric tốt hơn.

Historical giữ hàm CVaR cũ: trung bình `max(1,int(M*(1-alpha)))` loss lớn nhất.
Do biểu diễn float của 0.8, với M=200 code cũ lấy **39**, không phải đúng 40.
Controlled giữ fractional tail mass của V2. Hai định nghĩa không được trộn.
Tất cả variant trong một protocol dùng cùng evaluation trên toàn bộ task có
validation; không chỉ trên các task do Leader chọn.

Audit split còn tìm thấy **seed 7 historical không có validation cho task 173
(zero-based)**. Bắt giữ nguyên split cũ và đồng thời yêu cầu đủ 200 task có
validation là hai điều không thể thỏa cùng lúc với seed đó. Suite giữ split
cũ và quy tắc nanmean/CVaR loại task không có dữ liệu; ghi denominator là 199,
ID task thiếu và JSON `null` cho loss không xác định. Đây là absence, không
phải imputation hoặc thay thế prediction NaN. Các seed còn lại và controlled
có đủ 200 task validation. Không dùng historical làm bằng chứng duy nhất về
generalization. Local fit và meta leader dùng cùng validation rows; task thiếu
validation dùng training-loss fallback vốn có, không truy cập target-test data.

## Chạy trên Kaggle

Upload `metagamebo_forrester_10seeds.zip` làm Input, bật GPU và giải nén source
vào `/kaggle/working/metagamebo_10seeds`. ZIP gồm bốn kết quả seed 0 đã xác minh
ở `seeded_results/`; không gồm dataset, môi trường hoặc model weights.

```python
%cd /kaggle/working/metagamebo_10seeds

# Smoke nhỏ, output pilot riêng; không phải thí nghiệm chính.
!python kaggle_run.py --benchmarks forrester --forrester-10seeds --seeds 1 --dry-run -- --protocol both

# Nhóm chính controlled, kế thừa seed 0 đã đo.
!python kaggle_run.py --benchmarks forrester --forrester-10seeds --seeds 10 --hours 11 --resume seeded_results
```

Chạy lại đúng lệnh sẽ tiếp tục từ checkpoint hoặc bỏ qua run success có metadata
khớp. Hết soft budget không có nghĩa đủ 40 run. Giữ output notebook giữa các
phiên. Phiên sau gắn output cũ và dùng `--resume` trỏ tới ROOT suite đó, thay vì
chỉ `seeded_results`. Không đổi source hay hyperparameter giữa các phiên.

CLI chi tiết, chạy từ thư mục source:

```bash
# Historical riêng; không tái sử dụng controlled làm historical.
python -m experiments.forrester_10seeds --protocol historical --seeds 10 --hours 11
# Chỉ một variant/seed; bảng vẫn ghi trạng thái các seed còn thiếu.
python -m experiments.forrester_10seeds --protocol controlled --variants I21 --seed-values 3
# Seed range: 3,4,5 (STOP không bao gồm).
python -m experiments.forrester_10seeds --protocol controlled --seed-range 3 6
# Nhóm bổ sung, không tự chạy khi chọn nhóm chính.
python -m experiments.forrester_10seeds --protocol controlled --variants C D --seeds 10
# Chỉ dựng lại bảng và hình từ kết quả hiện có.
python -m experiments.forrester_10seeds --protocol controlled --report-only
# Import/audit trực tiếp những ZIP kết quả được cung cấp.
python -m experiments.forrester_10seeds --import-archive "/path/results version 2.zip" "/path/result version 2.1.zip" --audit-only
```

Lệnh mặc định sắp xếp seed-first: seed 0 A/E/I20/I21 rồi seed 1... Baseline cache
được dùng chung trong cùng protocol/split/config. Baseline cũ có thể chuyển từ
JSON đã xác minh sang cache mới nếu actual device và điều kiện fit khớp; không
load các checkpoint torch từ archive. Không coi thời gian cache-hit và cold fit
là cùng điều kiện khi phân tích runtime.

## Output và thống kê

`results/metagamebo_forrester_10seeds/{controlled,historical}/` chứa các thư mục
`remake_cvar_kde`, `kl_dro_v1`, `kl_dro_v2`, `kl_dro_v2_1` và optional C/D.
Mỗi thư mục có seed JSON, config và checkpoint. Thư mục `summary/` có:

- benchmark, comparison, stability Markdown;
- summary, per-seed, paired CSV;
- training curves bốn panel PNG/PDF;
- ESS, entropy, maximum weight, scheduled/effective temperature, activation PNG;
- experiment_status.json và experiment_config.json.

SE = sample std(ddof=1)/sqrt(N successful seeds), không dùng 200 task như 200
seed. Nếu chỉ một seed, SE/CI không xác định (null), không báo SE=0.
Paired difference = proposed-baseline; improvement % dương nghĩa loss giảm;
win/loss/tie dùng tolerance 1e-12. CI95 là Student-t trên paired differences,
mang tính mô tả và chưa hiệu chỉnh multiple comparisons. Không bỏ failed hoặc
incomplete seed ra khỏi bảng trạng thái. Chưa đủ 10 seed thì tiêu đề hình và
legend nói rõ số thực tế. Không tạo kết quả giả để hoàn thiện bảng.

Raw training log cũ được giữ nguyên. Trường `history` thêm điểm evaluation
post-update cuối ở iteration 2000; weights ở điểm đó là weights đã dùng tại
bước 1999, có `weight_iteration` rõ ràng. Activation frequency đo ở các mốc
được log, không giả vờ là thống kê mọi iteration.

Training checkpoint giữ model, optimizer, sample selector/RNG và log; có thể
tiếp tục sau gradient step hoàn tất. Local fit bị ngắt khởi động lại task đó,
những task local đã cache không fit lại. Hard kill có thể mất phần sau checkpoint
gần nhất. Import chỉ nhận run hoàn tất có provenance hợp lệ; không migrate
checkpoint training cũ sang schema mới. Lỗi ngoài phạm vi thuật toán mới sẽ
được ghi nhận, không âm thầm sửa follower/architecture.

Các metric này là classifier weighted BCE ở meta-training, không chứng minh
BO regret trên unseen targets. Chỉ sau đủ 10 seed mới đánh giá độ ổn định,
convergence và dấu của paired improvement; không mặc định KL-DRO phải thắng.
