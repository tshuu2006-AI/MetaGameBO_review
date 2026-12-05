# Audit baseline CVaR-KDE cho Smooth CVaR

## Kết quả kiểm kê

Tên archive được yêu cầu, `metagamebo_10seeds_results.zip`, không có trong workspace tại thời điểm kiểm tra. Archive gần nhất là `metagamebo_forrester_10seeds.zip`, nhưng nội dung `seeded_results/controlled/remake_cvar_kde/` chỉ có `seed0.json`; không có seed 1–9.

Seed 0 có metadata tương thích với benchmark controlled dự kiến:

- 200 task, 32 observation/task, 2000 iteration;
- observation-level split, không overlap observation ID;
- Adam learning rate 0.001, training/evaluation alpha 0.8;
- LFBO weighting, k-DPP follower và gradient clipping 1.0;
- fractional-tail empirical CVaR cho reporting;
- held-out Average Loss = 0.6517633749;
- held-out CVaR0.8 = 0.9103588304;
- runtime = 116.4692 giây trên CUDA.

Runner kiểm tra thêm hash dataset, split và initialization theo từng seed trước khi paired. Nó chỉ so sánh digest của các shared component; thay đổi digest của file selector do thêm J1/J2 không tự động làm baseline vô hiệu.

## Hệ quả

Bảng headline trong đề bài (Average Loss 0.6471 ± 0.00447; CVaR0.8 0.9167 ± 0.00631) không cung cấp đủ 10 giá trị theo seed để tái tạo paired differences hoặc confidence interval. Vì vậy implementation không biến các mean/SE này thành per-seed data và không trình bày comparison 10-seed như đã được kiểm soát.

Khi cung cấp đúng archive 10 seed qua `--baseline`, runner sẽ audit từng JSON và dùng đúng giao của các seed hoàn tất/tương thích. Nếu chỉ có seed 0, báo cáo ghi `Seeds = 1` và không tính 95% paired CI.
