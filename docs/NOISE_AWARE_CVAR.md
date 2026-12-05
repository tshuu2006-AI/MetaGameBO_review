# Noise-Aware CVaR cho MetaGameBO Remake

## 1. Điểm yếu của CVaR gốc

Bài báo MetaGameBO mô tả việc tính loss của mọi source task, ước lượng phân vị mức `α = 0.8` bằng Gaussian KDE, rồi chọn cứng các task có loss lớn hơn hoặc bằng ngưỡng. Với 200 task, CVaR thực nghiệm có tail mass 40 task, nhưng tập do KDE chọn không bắt buộc có đúng 40 phần tử.

Workspace này không phải checkout sạch của mã tác giả. Nó là repository nghiên cứu chứa hai nhánh khác nhau:

- `models/metagamebo_original`: wrapper của mã tác giả. Trainer được phát hành thực tế sắp xếp loss và lấy top 20%, không gọi KDE.
- `models/metagamebo_remake`: bản tái lập theo thuật toán trong bài báo, có Gaussian KDE và hard selection.

NA-CVaR được gắn vào bản Remake. Loss tức thời cao có thể biểu diễn task khó thật, nhưng cũng có thể là outlier tạm thời hoặc estimate có độ dao động lớn. CVaR-KDE gốc không phân biệt các trường hợp này.

## 2. Đề xuất cải tiến

Chỉ thay tín hiệu đưa vào leader. Follower vẫn nhận mảng chỉ số task theo đúng interface cũ; k-DPP, utility weight, cập nhật nhân, loss, regularization, Adam và toàn bộ target-task adaptation không đổi.

- N1 — Stable CVaR: sau 50 iteration warm-up bằng raw loss, đưa EMA difficulty vào CVaR-KDE.
- N2 — Noise-Aware CVaR: sau warm-up, đưa EMA difficulty trừ instability penalty vào CVaR-KDE.

Mọi task được quan sát ở mỗi iteration của training loop hiện tại, kể cả task không được chọn để cập nhật gradient. Không có full forward pass mới. Estimator không dùng số ngẫu nhiên, không nằm trong autograd, tốn `O(M)` bộ nhớ và `O(M)` thời gian mỗi iteration.

## 3. Công thức toán học

Với raw task loss `L_i(t)`:

```text
D_i(t) = β D_i(t-1) + (1-β) L_i(t)
V_i(t) = β_v V_i(t-1) + (1-β_v) [L_i(t)-D_i(t-1)]²
U_i(t) = sqrt(max(V_i(t), 0) + ε)
```

Lần quan sát đầu tiên dùng `D_i=L_i`, `V_i=0`. Priority:

```text
raw:         S_i(t) = L_i(t)
ema (N1):    S_i(t) = D_i(t)
N2:          S_i(t) = D_i(t) - γ U_i(t)
```

Leader giữ nguyên:

```text
ξ_t = GaussianKDEQuantile({S_i(t)}, α)
T_hard(t) = {i | S_i(t) >= ξ_t}
```

Loss tối ưu vẫn là raw weighted BCE của các task trong `T_hard`, không phải `S_i`.

## 4. Chứng minh sơ lược

Giả sử `L_i(t)=μ_i+ε_i(t)`, với `μ_i` cố định, nhiễu độc lập theo thời gian, kỳ vọng 0 và phương sai `σ_i²`. Ở trạng thái dừng:

```text
Var[D_i] = β² Var[D_i] + (1-β)² σ_i²
         = (1-β)/(1+β) σ_i².
```

Với `β=0.9`, hệ số là `0.1/1.9 ≈ 0.05263`. Đây chỉ là kết quả dưới giả thiết độc lập. Tự tương quan dương làm mức giảm phương sai yếu hơn. EMA cũng tạo độ trễ và bị bias khi difficulty thật thay đổi.

Nếu `D_A=D_B`, `U_A<U_B`, `γ>0`, thì:

```text
S_A-S_B = γ(U_B-U_A) > 0.
```

Tổng quát, `S_A>S_B` khi và chỉ khi `D_A-D_B > γ(U_A-U_B)`. Vì vậy `γ` đổi trực tiếp difficulty margin lấy instability penalty. `U_i` là proxy cho biến động theo thời gian, không phải estimate chính xác của aleatoric noise.

## 5. Pseudocode

```text
initialize D, V as empty
for t = 0 ... T-1:
    L = losses_of_all_source_tasks(model)
    for every observed task i:
        if first observation: D_i = L_i; V_i = 0
        else:
            V_i = β_v V_i + (1-β_v)(L_i-D_i_old)^2
            D_i = β D_i + (1-β)L_i

    if t < warmup or mode == raw: S = L
    elif mode == ema:             S = D
    else:                         S = D - γ sqrt(V+ε)

    hard = original_CVaR_KDE_selector(S)
    samples = unchanged_kDPP_follower(hard)
    optimize unchanged raw training loss(samples)
    update unchanged multiplicative sample weights
```

## 6. Kết quả thực nghiệm

Đã chạy Stage 1 đúng cấu hình 200 source task × 32 observation, 2.000 iteration, seed 0–1, không chạy BO và không chạy lại baseline:

| Biến thể | Seed | Held-out Average Loss | Held-out CVaR0.8 |
|---|---:|---:|---:|
| N1 — Stable CVaR | 0 | 0.666400 | 1.015643 |
| N1 — Stable CVaR | 1 | 0.612733 | 0.939417 |
| N2 — Noise-Aware CVaR | 0 | 0.664422 | 1.006793 |
| N2 — Noise-Aware CVaR | 1 | 0.625388 | 0.976669 |

Tổng hợp exploratory (mean ± standard error):

| Biến thể | Average Loss | CVaR0.8 | Runtime/seed (giây) |
|---|---:|---:|---:|
| N1 | 0.639567 ± 0.026834 | 0.977530 ± 0.038113 | 195.84 ± 0.12 |
| N2 | 0.644905 ± 0.019517 | 0.991731 ± 0.015062 | 195.02 ± 0.82 |

Trên hai seed này, N1 tốt hơn N2 ở cả hai metric tổng hợp. Tuy nhiên chưa có baseline tương thích theo từng seed để tạo paired comparison, và hai seed không đủ để kết luận phương pháp cải thiện CVaR.

Headline cũ `Average Loss 0.6471 ± 0.00447`, `CVaR0.8 0.9167 ± 0.00631` chỉ được giữ như tham chiếu. Các file legacy không mang source hash và metadata đầy đủ để chứng minh equivalence theo seed, nên runner không tự tạo paired comparison hay relative improvement từ các số này.

Kiểm tra nhanh:

```bash
python -m experiments.forrester_noise_aware_cvar --mode ema --seeds 2 --iterations 2000 --alpha 0.8 --beta 0.9 --warmup 50 --no-baseline
python -m experiments.forrester_noise_aware_cvar --mode noise_aware --seeds 2 --iterations 2000 --alpha 0.8 --beta 0.9 --beta-v 0.9 --gamma 0.5 --warmup 50 --no-baseline
```

Trên Kaggle, chạy từ thư mục repository. Có thể kiểm tra config mà không train bằng `--dry-run`. `--resume` chỉ bỏ qua seed đã hoàn tất khi `config_id` khớp chính xác. Mỗi seed được ghi ngay sau khi hoàn tất.

Stage 2 dùng `--seeds 10`, chỉ nên chạy sau khi xem N1/N2 trên seed 0–1. Nếu chọn cấu hình bằng hai seed này rồi tổng hợp seed 0–9, kết quả vẫn mang tính exploratory, không phải confirmatory độc lập.

## 7. Giới hạn của phương pháp

- Giảm variance của EMA không bảo đảm giảm Average Loss hoặc CVaR downstream.
- Difficulty thay đổi nhanh do học thật cũng tạo residual lớn; N2 có thể phạt nhầm một task khó nhưng đang học nhanh.
- Task có observation noise cao nhưng loss tổng hợp ổn định theo thời gian có thể không bị phát hiện.
- Irreducible noise không bị “loại bỏ”; estimator chỉ thay đổi thứ tự ưu tiên tạm thời và mọi task vẫn có thể được chọn về sau.
- KDE trên score đã điều chỉnh có thể chọn số task khác top-40; đây là hành vi chủ ý để không thêm biến thực nghiệm Top-K.
- Thiết kế controlled-noise tương lai nên cố định một tập task bị corrupt, tách clean evaluation observations, thử label/output noise ở nhiều mức, và so sánh raw CVaR-KDE, N1, N2. Không chạy thiết kế này mặc định.
- N3 learnability-aware chưa được cài đặt. Learning progress chịu selection bias vì task được train nhiều có cơ hội thể hiện progress nhiều hơn.
