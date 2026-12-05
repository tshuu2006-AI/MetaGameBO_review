# Dual-Metric Gradient-Utility-Aware CVaR

## 1. Điểm yếu của CVaR gốc

Kho hiện tại là MetaGameBO Remake trong `MetaGameBO_review`, tại commit nền `dd5bb39a`. [Bài báo MetaGameBO](../paper.pdf), Eq. (1–2) và Algorithm 1, mô tả chọn cứng theo ngưỡng KDE Gaussian. Remake dùng băng thông Silverman, dò CDF trên lưới 1.000 điểm trong khoảng score và trả chỉ số có score ≥ ngưỡng. Khi tập rỗng, Leader chọn argmax. Trainer tác giả trong `test/MetaGameBO` sắp loss và lấy một số lượng cố định theo tỷ lệ tail. GU-CVaR tái sử dụng `CVaRTasks.select` của Remake.

Loss đo độ khó tại tham số hiện tại. Hai task có loss cao tương đương có thể tạo update theo hướng rất khác nhau đối với phần còn lại của dữ liệu.

## 2. Hướng cải tiến

Với gradient theo task $g_i$, tính cosine với $g_{avg}$ và $g_{tail}$. Lấy $A_i = \min(A_{avg,i}, A_{tail,i})$ để một hướng xung đột kéo priority xuống. Điểm đưa vào KDE là $S_i = L_i(1+\kappa A_i)$. Chỉ số task do KDE chọn được truyền cho k-DPP Follower. Loss và update của Follower dùng weighted BCE gốc cùng regularization embedding.

Cấu hình mặc định dùng raw loss, (\alpha=0.8), (\kappa=0.5), warm-up 50 bước và refresh alignment mỗi 10 bước. Dữ liệu gồm 200 task Forrester × 32 observation, Adam LR 0,001, 2.000 bước, log mỗi 50 bước và BO budget 0. Runner cũng hỗ trợ `--difficulty ema` để nghiên cứu sau.

## 3. Chứng minh toán học sơ lược

Với update giả định $\theta' = \theta - \eta g_i$ và mục tiêu khả vi $J$, Taylor bậc nhất cho $J(\theta') \approx J(\theta)-\eta\langle \nabla J,g_i\rangle$. Hai tích vô hướng dương biểu diễn một hướng giảm cục bộ chung cho hai mục tiêu. Tích âm biểu diễn xung đột. Cosine chuẩn hóa theo hai norm và trả 0 khi một gradient bằng 0.

- $g_{avg}=M^{-1}\sum_i g_i$.
- CVaR thực nghiệm có dạng $\max_q\sum_i q_iL_i$ với $\sum_iq_i=1$ và $0\le q_i\le1/[M(1-\alpha)]$. Khi vector trọng số tối ưu là duy nhất, $g_{tail}=\sum_iq_i g_i$, kể cả khi phần tử cuối chỉ nhận một phần tail mass. Với 200 task, tail mass lý thuyết là 40.
- Khi loss đồng hạng ở biên, implementation chia đều mass còn lại vào các task đồng hạng để lấy một subgradient. Đạo hàm theo hướng bằng giá trị lớn nhất của tích vô hướng trên các phân bổ mass tối ưu. Dấu tích vô hướng với một subgradient chưa đủ để kết luận hướng giảm ở điểm gãy. Xem [Acerbi và Tasche, On the coherence of Expected Shortfall](https://arxiv.org/abs/cond-mat/0104295).
- Vì $A_i\in[-1,1]$ và $L_i\ge0$, ta có $(1-\kappa)L_i\le S_i\le(1+\kappa)L_i$. Khi $\kappa=0$, $S_i=L_i$.

Reporting tiếp tục dùng CVaR lịch sử qua `models.base.cvar`: lấy trung bình `max(1, int(n * (1-alpha)))` loss lớn nhất sau khi bỏ NaN. Do làm tròn xuống số thực, biểu thức Python có thể cho 39 ở (n=200,\alpha=0.8). Tail tham chiếu dùng phân bổ fractional riêng cho phép tính alignment. Số task KDE chọn phụ thuộc ngưỡng tại từng bước.

## 4. Hiệu quả tính toán và kiểm chứng

Logit thật là $m(x)+\phi(x)^Tz_i$, trong đó $m(x)=w^T\phi(x)+b$. Gradient theo $(w,b)$ của task $i$ là trung bình theo số dòng training $n_i$ của $a(\sigma(\text{logit})-y)[\phi(x),1]$. $a$ là trọng số LFBO cố định mà Leader dùng. Regularizer KS/covariance chỉ phụ thuộc embedding nên có đạo hàm bằng 0 theo head chung.

Hook đọc `phi` đúng lúc lượt forward eval sẵn có gọi `net.mean`. Tích lũy `index_add_` gộp vector gradient theo task ID dưới `no_grad`. Cache giữ hai cosine cho mỗi task giữa các lần refresh. Runner ghi thời gian tính alignment và thời gian select/update của Follower thành hai cột riêng.

Gradient analytical khớp autograd cả trọng số và bias với sai số cho phép (10^{-12}) tương đối và (10^{-13}) tuyệt đối. Kiểm tra (\kappa=0) khớp chính xác raw loss, priority, ngưỡng, task ID, mẫu k-DPP, weight update, training loss và norm gradient qua các mốc 1, 10, 50. Tham số và metric cuối cũng khớp.

Chẩn đoán 12 task Forrester seed 0 với mạng nhỏ cho Spearman giữa head và toàn mạng ở alignment avg/tail/min là 0,874/0,909/0,853 khi khởi tạo và 0,944/0,958/0,937 sau 10 update. Dấu của hai cosine khớp trên tập chẩn đoán. MAE cosine avg/tail nằm trong khoảng 0,085–0,110. Kết quả này chỉ mô tả hai trạng thái đã đo.

## 5. Giới hạn và audit dữ liệu

LFBO tạo hai dòng từ một số observation, sau đó pipeline chia train/held-out theo dòng. Audit 200 × 32 cho thấy 723 và 712 cặp (task ID, observation ID) xuất hiện ở cả hai split tại seed 0 và 1. Tỷ trọng tổng utility weight của lớp dương ở train/held-out lần lượt là 49,80%/50,78% và 50,66%/47,24%. Các metric held-out vì vậy đo trên dòng giữ lại theo giao thức lịch sử. Leader chỉ dùng dòng training để tính alignment.

Ở artifact N2 hiện có, tương quan Spearman giữa raw loss ở log cuối và loss held-out sau cập nhật cuối là −0,313 và −0,215. Tập chọn cuối có lần lượt 30 và 33 task, đều giao 0 task với 40 loss held-out lớn nhất trong cùng run. Các giá trị N2 lưu tại workspace cho mean 0,644905 và 0,991731, khác số nêu trong brief. Bộ dữ liệu Forrester sinh cặp đầu vào/đầu ra theo hàm xác định sau khi lấy tham số task. Code không tiêm thêm nhiễu quan sát.

Baseline controlled có sẵn dùng tách theo observation, CVaR fractional và clip gradient 1,0. Vì cấu hình đó khác runner hiện tại, số liệu từ baseline này chỉ dùng tham khảo. So sánh ghép cặp chỉ được sinh khi bản ghi raw CVaR-KDE có cùng protocol, mã nguồn, môi trường và fingerprint episode. Mặc định notebook chỉ lên lịch GU-CVaR.

Taylor sử dụng gradient tại một điểm và bước đủ nhỏ. Adam, regularization, embedding noise ở train mode và mẫu k-DPP có thể đổi hướng update thực. Gradient lớp cuối bỏ qua phần biểu diễn và embedding. Cache càng cũ càng có thể lệch khỏi mô hình hiện tại. Task xung đột vẫn có thể lọt vào tail KDE. Alignment theo training objective chưa chứng minh khả năng giảm đồng thời hai metric held-out hay phát hiện noise. Forrester và hai seed chỉ là đánh giá thăm dò.

## 6. Chạy trên Kaggle

Import `kaggle_forrester_gu_cvar.ipynb`, thêm `metagamebo_gu_cvar.zip` vào Input và chạy tất cả các cell. Notebook lưu kết quả từng seed và xuất `/kaggle/working/forrester_gu_cvar_results.zip`. Để chạy CLI từ thư mục dự án:

```bash
python -m experiments.forrester_gradient_utility_cvar \
  --seeds 2 --iterations 2000 --alpha 0.8 --kappa 0.5 \
  --alignment-interval 10 --warmup 50 --gradient-mode last_layer \
  --no-baseline --resume --output /kaggle/working/results/forrester_gu_cvar
```

Đổi `SEEDS = 10` để mở rộng. Seed đã hoàn tất được tái sử dụng khi fingerprint khớp và JSON vẫn nằm trong `seed_results/`. Để tiếp tục qua một phiên Kaggle mới, khôi phục cây output từ ZIP trước khi chạy. `--hours` dừng ở ranh giới iteration và chạy lại seed dở dang trong lần resume. Các run 2.000 bước chưa được thực thi trong quá trình phát triển.
