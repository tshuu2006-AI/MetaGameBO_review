# Điểm mạnh của MetaGameBO (AAAI-26): chứng minh và kiểm chứng

Tài liệu này nêu ba điểm mạnh của MetaGameBO về ý tưởng, lý thuyết và phương pháp luận, và so sánh với các công trình trước. Mỗi điểm có:
- một chứng minh tường minh, ngay trong tài liệu này;
- một phép kiểm bằng code trong [`strengths.ipynb`](strengths.ipynb). Phép kiểm này dùng để xác nhận chứng minh đúng, chứ không thay cho chứng minh.

Mỗi điểm mạnh ứng với một mục của phần phân tích lý thuyết:

| Điểm mạnh | Mục phân tích |
|---|---|
| 1. CVaR thay cho trung bình | The formulation and the objective |
| 2. Trò chơi mức task và Định lý 1 | Soundness of the claims |
| 3. Bền hơn khi target lệch phân phối | Complexity and generality (phần generality: kết quả còn giữ khi task mục tiêu khác lúc train) |

**Không dùng số liệu của bài báo làm bằng chứng.** Code công bố của tác giả có lỗi, nên các con số trong bài không tin được. Bằng chứng ở đây chỉ gồm ba loại:
- chứng minh toán học;
- phép kiểm tự chứa trong notebook;
- số đo của chính nhóm trong bản tái lập. Các số này được ghi rõ nguồn và nằm trong `report/`, không có trên nhánh này.

**Notebook.**
- Kiểm mỗi điểm mạnh trên nhiều setting (họ task, α, μ, tỉ lệ task thiểu số) và nhiều seed: 50 seed cho điểm mạnh 1 và 3, 20 seed cho điểm mạnh 2.
- Cần `numpy`, `scipy`, `matplotlib`. Dữ liệu thật đọc từ cache HPO-B của dự án (`benchmarks/data/hpob_cache/*.npz`); không có cache thì các setting HPO-B bị bỏ qua. Không dùng code nào khác của dự án.
- Mỗi setting được log thành một run W&B nếu đã cài `wandb` và đặt `WANDB_PROJECT` (xem phần Chạy lại).
- Chạy hết khoảng 4 phút trên CPU 4 luồng, bộ nhớ đỉnh 350 MB. `STRENGTHS_QUICK=1` chạy bản rút gọn trong khoảng 20 giây.
- Seed của mỗi setting là (crc32 của tên setting, chỉ số seed), nên lặp lại được giữa các lần chạy. Chỉ các con số thời gian thay đổi theo máy.

## Tóm tắt

| | Điểm mạnh | So với công trình trước | Chứng minh | Kiểm chứng |
|---|---|---|---|---|
| 1 | **Ý tưởng:** meta-train mô hình likelihood-free cho Bayesian optimization theo CVaR của loss giữa các task, thay vì loss trung bình | MALIBO (Pan et al. 2024), ABLR (Perrone et al. 2018) và FSBO (Wistuba & Grabocka 2021) tối ưu loss trung bình trên các task. Tối ưu đuôi của phân phối loss theo task đã có trong few-shot meta-learning (TR-MAML, Collins et al. 2020; DR-MAML, Wang et al. 2023; Lv et al. 2024), nhưng chưa có trong các phương pháp meta-learning cho Bayesian optimization nêu trên. | Mệnh đề 1, 2 | Ablation của bản tái lập; notebook mục 1: 26 setting × 50 seed, giữ ở 24 |
| 2 | **Lý thuyết:** trong chế độ lồi mạnh mà bài giả thiết, trò chơi mức task (Eq. 5) có cân bằng trùng với nghiệm CVaR, phần mức task của Algorithm 1 là projected subgradient descent trên CVaR, và phần θ của Định lý 1 đúng, với cận chặt hơn | Kết quả hội tụ của TR-MAML dành cho trường hợp xấu nhất (max trên các task). Ở đây là CVaR, nằm giữa trung bình và xấu nhất. | Mệnh đề 3, 4, 5 | Notebook mục 2: 10 setting × 20 seed, giữ ở cả 10 |
| 3 | **Tính tổng quát:** khi task mục tiêu chứa nhiều task khó hơn lúc meta-train (distribution shift), mô hình CVaR giữ loss gần như không đổi, còn mô hình trung bình xấu đi nhanh | MALIBO, ABLR và FSBO tối ưu trung bình nên hiệu năng phụ thuộc vào việc target giống phân phối lúc train. Bài nêu đây là hạn chế thứ hai của các phương pháp trước ("distribution shift vulnerability"). | Hệ quả của Mệnh đề 1 | Notebook mục 3: 26 setting × 50 seed, giữ ở 24 |

**Ký hiệu.**
- Có $M$ task meta-training. Task $i$ có loss $L_i(\theta)$, mức tin cậy là $\alpha$.
- Đặt $K = (1-\alpha)M$ và giả sử $K$ là số nguyên.
- Tập bất định của CVaR là $Q_\alpha = \lbrace q \in \mathbb{R}^M : q_i \ge 0,\ \sum_i q_i = 1,\ q_i \le 1/K \rbrace$.
- Ký hiệu $f(\theta, q) = \sum_i q_i L_i(\theta)$.

**Setting gốc trong notebook.** Notebook còn bốn họ task khác (mục 0 của notebook); dưới đây là setting gốc mà các biến thể xoay quanh.
- Mỗi seed tạo 50 task meta-training thuộc họ hàm Forrester, trong đó 40 task "điển hình" và 10 task "lật" ($x \to 1-x$). Nhóm task lật là nhóm thiểu số khó.
- Tham số $A, B, C$ được lấy ngẫu nhiên, thang đo của $y$ trải từ $10^{-2}$ đến $10^{3}$. Mỗi task có 64 điểm.
- Nhãn likelihood-free là $z = 1$ khi $y$ thuộc 20 % nhỏ nhất. Trọng số theo Eq. 3, cân bằng hai lớp.
- Meta-learner là một classifier logistic dùng chung trên 12 đặc trưng RBF (24 random Fourier features khi số chiều lớn hơn 1), có ridge $\mu = 0.05$. Loss là weighted binary cross-entropy và $\mu$-strongly convex, đúng giả thiết của bài.
- $\alpha = 0.8$, tức $K = 10$.

---

## 1. Ý tưởng: tối ưu đuôi của phân phối loss theo task

**Vấn đề.** MALIBO, ABLR và FSBO học một mô hình dùng chung bằng cách cực tiểu loss trung bình trên các task nguồn. Khi các task nguồn không đồng nhất, mục tiêu trung bình để nhóm task đông áp đảo nhóm task hiếm. Nếu task mục tiêu giống nhóm hiếm, mô hình meta-learned dẫn đường sai.

**Đề xuất của bài.** Cực tiểu CVaR của loss theo task (Eq. 1, 2, 5): ở mỗi vòng chỉ huấn luyện trên phần đuôi gồm $K$ task có loss cao nhất.

**So với các công trình trước.**
- Trong few-shot meta-learning, TR-MAML cực tiểu loss của task xấu nhất. Đó là trường hợp $K = 1$, rất nhạy với một task nhiễu.
- DR-MAML và Lv et al. 2024 cực tiểu tail task risk dạng CVaR cho MAML.
- MetaGameBO đưa cùng ý tưởng sang meta-learning cho Bayesian optimization. Ở đó loss của mỗi task là loss phân loại likelihood-free. Mệnh đề 2 cho thấy chính loại loss này làm các task so sánh được với nhau.

### Mệnh đề 1 — CVaR chặn trên mọi nhóm task đủ lớn

1. $\mathrm{CVaR}_\alpha = \max_{q \in Q_\alpha} \sum_i q_i L_i$ bằng trung bình của $K$ loss lớn nhất.
2. Với mọi nhóm task $S$ có $|S| \ge K$, ta có $\frac{1}{|S|}\sum_{i\in S} L_i \le \mathrm{CVaR}_\alpha$.

*Chứng minh.*
- Ý 1: $\sum_i q_i L_i$ là hàm tuyến tính trên $Q_\alpha$. Chuyển khối lượng từ một task có loss nhỏ hơn sang một task có loss lớn hơn còn chưa chạm trần $1/K$ thì giá trị không giảm. Vì vậy nghiệm tối ưu đặt đúng $1/K$ lên $K$ loss lớn nhất.
- Ý 2: phân phối đều trên $S$ có $q_i = 1/|S| \le 1/K$, nên thuộc $Q_\alpha$. Theo ý 1, giá trị của nó không vượt quá $\mathrm{CVaR}_\alpha$. $\blacksquare$

**Hệ quả.** Cực tiểu CVaR là cực tiểu một cận trên chung cho loss trung bình của *mọi* nhóm chiếm ít nhất $1-\alpha$ số task, mà không cần biết trước các nhóm đó. $K = M$ cho lại mục tiêu trung bình; $K = 1$ cho mục tiêu xấu nhất của TR-MAML. Như vậy CVaR nội suy giữa hai thái cực.

### Mệnh đề 2 — Điều kiện cần: loss của các task so sánh được

CVaR giữa các task chỉ có nghĩa khi loss của các task cùng một thang đo. Đặt $z_j = \mathbf{1}[y_j \le y_{th}]$, trong đó $y_{th}$ là một thống kê thứ tự của $y$.
1. Nhãn $z$ không đổi khi thay $y$ bằng $g(y)$, với $g$ là bất kỳ hàm tăng ngặt nào.
2. Trọng số Eq. 3 sau khi cân bằng lớp không đổi khi thay $y$ bằng $ay+b$ với $a > 0$.

*Chứng minh.*
- Ý 1: $g$ giữ thứ tự, nên $g(y_{th})$ là đúng thống kê thứ tự đó của $g(y)$.
- Ý 2: với lớp tốt, $(ay_{th}+b)-(ay_j+b) = a(y_{th}-y_j)$, và hệ số $a$ bị triệt tiêu khi chuẩn hóa trong lớp. Lớp tham chiếu nhận hằng số. $\blacksquare$

**Phạm vi.** Trọng số Eq. 3 chỉ bất biến với biến đổi affine, ngang với việc chuẩn hóa $y$ theo task mà các phương pháp dựa trên GP vẫn làm. Vì vậy mệnh đề này là điều kiện cần cho ý tưởng, không tính là điểm mạnh riêng.

### Bằng chứng từ bản tái lập của nhóm

Nguồn: `report/tables/tab_ablation_remake.tex`, Forrester, 5 seed, mạng MALIBO đầy đủ. Bật riêng mức task (CVaR) giảm loss held-out so với MALIBO ở cả hai cách gán nhãn:
- nhãn LFBO: $-10\%$ (Average) và $-15\%$ (CVaR);
- Eq. 3 như bài viết: $-26\%$ và $-29\%$.

### Kiểm chứng (notebook, mục 1)

**Mệnh đề 1 và 2 trên mọi họ task.** Kiểm trên 4 họ tổng hợp và 16 search space HPO-B, 20 seed mỗi họ.
- **Mệnh đề 1.** Mỗi seed thử 2 000 nhóm task ngẫu nhiên có cỡ ít nhất $K$. Không nhóm nào có trung bình vượt CVaR. Biên nhỏ nhất là $-2.2\cdot10^{-16}$, tức bằng 0 trong sai số làm tròn, xảy ra khi nhóm ngẫu nhiên trùng đúng top-$K$.
- **Mệnh đề 2.**
  - Nhãn giống hệt dưới $y \to 3.7y-12$, $y \to 10^4y+5$ và $y \to y^3$, ở mọi họ.
  - Trọng số sai khác tối đa $1.2\cdot10^{-6}$ dưới hai biến đổi affine (sai số làm tròn của trọng số rất lệch), nhưng sai khác tới 3.16 dưới $y^3$.

**Huấn luyện theo trung bình và theo CVaR.**
- Theo trung bình là empirical risk minimization, đúng mục tiêu của MALIBO. Theo CVaR là $\min_\theta \mathrm{CVaR}_{\alpha}$, giải chính xác bằng dạng epigraph của Eq. 2.
- Mỗi seed sinh dữ liệu mới. Với họ tổng hợp: 50 task train và 200 task test. Với HPO-B: chia ngẫu nhiên 60 % dataset làm train, 40 % làm test.
- 50 seed mỗi setting. Kiểm định Wilcoxon theo cặp trên CVaR của loss test, hiệu chỉnh Holm trên toàn bộ 27 setting. "Giữ" nghĩa là p sau hiệu chỉnh < 0.05 và CVaR test giảm.
- Các cột Δ là thay đổi tương đối khi chuyển từ trung bình sang CVaR, lấy trung bình trên 50 seed.

| Setting | Số chiều | Δ CVaR test | Δ loss trung bình | Δ nhóm thiểu số | Seed CVaR tốt hơn | Kết luận |
|---|---|---|---|---|---|---|
| `forrester_mirror` (gốc) | 1 | $-24.9\%$ | $+15.8\%$ | $-27.4\%$ | 50/50 | giữ |
| `forrester_shift` | 1 | $-23.3\%$ | $+13.3\%$ | $-25.7\%$ | 50/50 | giữ |
| `branin_mirror` | 2 | $-3.4\%$ | $+5.0\%$ | $-3.4\%$ | 49/50 | giữ |
| `hartmann3_mirror` | 3 | $-15.6\%$ | $+10.0\%$ | $-16.0\%$ | 50/50 | giữ |
| gốc, thiểu số 10 % / 30 % | 1 | $-15.7\%$ / $-15.0\%$ | $+28.7\%$ / $+8.3\%$ | $-37.7\%$ / $-16.7\%$ | 50/50 | giữ |
| gốc, $\alpha$ = 0.7 / 0.9 | 1 | $-14.4\%$ / $-24.9\%$ | $+14.5\%$ / $+17.8\%$ | $-27.0\%$ / $-26.3\%$ | 50/50 | giữ |
| gốc, $M$ = 20 / 200 task train | 1 | $-24.3\%$ / $-24.8\%$ | $+15.7\%$ / $+16.0\%$ | $-27.0\%$ / $-26.8\%$ | 50/50 | giữ |
| HPO-B, 14 search space | 2–18 | từ $-0.5\%$ đến $-13.4\%$ | từ $+0.1\%$ đến $+23.6\%$ | – | 38–50/50 | giữ |
| HPO-B 7607 và 7609 | 9 | $-0.2\%$ và $+0.3\%$ | $+3.0\%$ và $+3.2\%$ | – | 29/50 và 20/50 | không có ý nghĩa ($p = 0.2$) |
| **Đối chứng:** gốc, không có task thiểu số | 1 | $+2.5\%$ | $+7.9\%$ | – | 7/50 | không, đúng dự đoán |

**Đọc kết quả.**
- Điểm mạnh giữ ở 24/26 setting. Trên dữ liệu tổng hợp có nhóm thiểu số, CVaR giảm loss của nhóm khó 3–38 %, và đổi lại loss trung bình tăng 5–29 %. Đây đúng là đánh đổi mà Mệnh đề 1 mô tả, không phải một cải thiện miễn phí.
- Trên HPO-B, nơi không có nhóm thiểu số được dựng sẵn, hiệu quả nhỏ hơn nhiều: phần lớn search space giảm CVaR test 0.5–13 %. Ở 7607 và 7609, không phát hiện khác biệt.
- Setting đối chứng xác nhận phạm vi: khi các task đồng nhất, CVaR làm *tăng* cả CVaR test lẫn loss trung bình.
- Hình forest plot trong notebook vẽ khoảng tin cậy 95 % của từng setting.

**Phạm vi.**
- Mệnh đề 1 chặn trên loss của các task **meta-training**. Nó không tự nói gì về một target task chưa thấy. Trên task test mới, kết quả trên chỉ là bằng chứng thực nghiệm.
- Bằng chứng trên là về loss phân loại của meta-learner, không phải regret của Bayesian optimization. Mối liên hệ "CVaR trên loss phân loại dẫn đến Bayesian optimization tốt hơn trên task khó" chưa được chứng minh. Trên bài toán Bayesian optimization thật, bản remake đầy đủ tìm ra tối ưu sớm hơn MALIBO trên HPOBench (trung vị 98 so với 186.5 bước, $p = 5.1\cdot10^{-5}$). Tuy vậy, kết quả này không tách riêng được cho mức task, và không lặp lại được trên NAS-Bench-201 và HPO-B.
- Khi các task nguồn đồng nhất, CVaR chỉ làm tăng loss mà không được gì (setting đối chứng). Trên dữ liệu HPO-B thật, hiệu quả nhỏ và không có ý nghĩa thống kê ở 2/16 search space.

---

## 2. Lý thuyết: trong chế độ lồi mạnh, trò chơi mức task nhất quán với CVaR và phần θ của Định lý 1 chứng minh được

**Bài báo phát biểu gì.** Điểm mạnh này chỉ gồm bốn phát biểu của bài, mỗi phát biểu có một mệnh đề và một phép kiểm tương ứng.

| Phát biểu của bài | Nội dung | Mệnh đề | Cột trong notebook |
|---|---|---|---|
| Eq. 2 và đoạn "Task-Level Robustness" | Dùng "CVaR's dual representation" để biến việc chọn task rời rạc thành bài toán liên tục; ngưỡng $\xi$ là $\alpha$-quantile của loss | Mệnh đề 1 (ý 1) | `err_Eq2` |
| Eq. 5 | Cân bằng Stackelberg: task selector (leader) chọn $q^\star_{task}$, meta-learner (follower) trả lời bằng $\theta^\star(q)$ | Mệnh đề 3 | `‖θ*(q̄)−θ̄‖`, `gap_Eq5` |
| Algorithm 1, dòng 5–6 và 11 | Chọn $T_{hard}$ gồm các task có loss vượt ngưỡng, rồi cập nhật $\theta$ bằng gradient | Mệnh đề 4 | `err_subgradient` |
| Theorem 1 (phần $\theta$) | $\mathbb{E}\lVert\theta^{(t)}-\theta^\star\rVert^2 \le O(\log t / t)$ | Mệnh đề 5 | `Thm1_bound` |

**Giả thiết của bài.**
- Mỗi $L_i$ là $\mu$-strongly convex và $L_L$-Lipschitz theo $\theta$.
- $\Theta$ và $Q_\alpha$ là tập compact. Ta giả sử thêm $\Theta$ lồi, để phép chiếu lên $\Theta$ được định nghĩa.

**Các điều kiện thêm, ngoài giả thiết của bài.** Mệnh đề 4 và 5 nói về một phiên bản lý tưởng của Algorithm 1:
- ngưỡng là top-$K$ chính xác, không phải quantile ước lượng bằng kernel density estimation như bài báo;
- bước học giảm dần $\eta_t = 1/(\mu t)$, không phải $\eta$ cố định;
- chỉ xét mức task, trọng số mẫu giữ cố định. Ở bản đầy đủ, k-DPP và Eq. 6 thay đổi trọng số mẫu qua từng bước, nên hàm mục tiêu cũng dịch chuyển.

Các điều kiện này, cùng giả thiết lồi mạnh, cho biết điểm mạnh này kéo dài đến đâu. Chúng được phân tích như giả thiết ẩn ở phần điểm yếu, không phải phần này.

### Mệnh đề 3 — Cân bằng Stackelberg của Eq. 5 là nghiệm của CVaR minimization

Đặt $\Phi(\theta) = \max_{q\in Q_\alpha} f(\theta,q)$ và $V(q) = \min_{\theta\in\Theta} f(\theta,q)$. Khi đó $\max_q V(q) = \min_\theta \Phi(\theta)$. Hơn nữa, với mọi $q^\star \in \arg\max V$, phản ứng tốt nhất $\theta^\star(q^\star)$ trùng với nghiệm duy nhất $\bar\theta$ của $\min_\theta \mathrm{CVaR}_\alpha$.

*Chứng minh.*
- $f$ lồi theo $\theta$, tuyến tính theo $q$, và hai tập đều lồi, compact. Định lý minimax của Sion cho $\max_q\min_\theta f = \min_\theta\max_q f = v^\star$.
- Với $q^\star \in \arg\max V$, ta có $f(\bar\theta, q^\star) \le \Phi(\bar\theta) = v^\star = V(q^\star) = \min_\theta f(\theta, q^\star)$. Vậy $\bar\theta$ cực tiểu hóa $f(\cdot, q^\star)$.
- Hàm $f(\cdot, q^\star)$ là $\mu$-strongly convex, nên nghiệm cực tiểu là duy nhất. Vậy $\theta^\star(q^\star) = \bar\theta$. $\blacksquare$

**Hệ quả.** Để task selector làm leader như Eq. 5 không làm sai lệch mục tiêu: lời giải trò chơi chính là meta-learner tối ưu theo CVaR.

### Mệnh đề 4 — Bước cập nhật mức task của Algorithm 1 là một subgradient của CVaR

Đặt $T_{hard}(\theta)$ là tập $K$ task có loss lớn nhất. Khi đó $\frac{1}{K}\sum_{i\in T_{hard}(\theta)} \nabla L_i(\theta) \in \partial\,\Phi(\theta)$.

*Chứng minh.* Theo Mệnh đề 1, phân phối đều trên $T_{hard}(\theta)$ là một nghiệm của $\max_q f(\theta, q)$. Định lý Danskin cho tập compact $Q_\alpha$ nói rằng gradient theo $\theta$ của $f$ tại mọi nghiệm như vậy là một subgradient của $\Phi$. $\blacksquare$

Như vậy, với các điều kiện ở đầu mục, "chọn task khó" rồi "đi gradient trên task khó" trong Algorithm 1 chính là projected subgradient descent trên $\Phi = \mathrm{CVaR}_\alpha$.

### Mệnh đề 5 — Tốc độ hội tụ, phần θ của Định lý 1

Với bước $\eta_t = 1/(\mu t)$ và phép chiếu lên $\Theta$, mọi $t \ge 2$ thỏa
$$\lVert\theta_t-\bar\theta\rVert^2 \le \frac{4G^2}{\mu^2 t}, \qquad G = L_L .$$
Cận này là $O(1/t)$, chặt hơn $O(\log t / t)$ mà Định lý 1 phát biểu.

*Chứng minh.*
1. $\Phi$ là supremum của các hàm $\mu$-strongly convex, nên cũng $\mu$-strongly convex. Lấy $\theta \in \Theta$ và $g \in \partial\Phi(\theta)$. Cộng hai bất đẳng thức
   - $\Phi(\bar\theta) \ge \Phi(\theta) + \langle g, \bar\theta-\theta\rangle + \tfrac{\mu}{2}\lVert\theta-\bar\theta\rVert^2$,
   - $\Phi(\theta) \ge \Phi(\bar\theta) + \tfrac{\mu}{2}\lVert\theta-\bar\theta\rVert^2$ (đúng vì $\bar\theta$ là cực tiểu trên $\Theta$),

   ta được $\langle g, \theta-\bar\theta\rangle \ge \mu\lVert\theta-\bar\theta\rVert^2$. Ngoài ra $\lVert g\rVert \le G$, vì $g$ là tổ hợp lồi của các $\nabla L_i$.
2. Phép chiếu không làm tăng khoảng cách. Đặt $a_t = \lVert\theta_t-\bar\theta\rVert^2$, ta có $a_{t+1} \le a_t - 2\eta_t\mu a_t + \eta_t^2G^2 = (1-\tfrac{2}{t})a_t + \tfrac{G^2}{\mu^2t^2}$.
3. Với $t=1$: $a_2 \le G^2/\mu^2 \le 4G^2/(2\mu^2)$.
4. Quy nạp với $C = 4G^2/\mu^2$: nếu $a_t \le C/t$ thì $a_{t+1} \le \frac{C}{t} - \frac{2C}{t^2} + \frac{C}{4t^2} \le \frac{C}{t} - \frac{C}{t(t+1)} = \frac{C}{t+1}$. $\blacksquare$

### Kiểm chứng (notebook, mục 2; 10 setting × 20 seed)

**Các setting.**
- bốn họ tổng hợp;
- setting gốc với $\alpha$ = 0.7, 0.9 và $\mu$ = 0.01, 0.2;
- hai search space HPO-B có số chiều khác nhau: 5859 (d = 6) và 5971 (d = 16), cả hai có ít nhất 50 dataset.

Mỗi seed dùng một bộ 50 task mới.

| Phát biểu | Phép kiểm | Kết quả xấu nhất trên 200 lần chạy |
|---|---|---|
| Eq. 2 | $\mathrm{CVaR}_\alpha$ tính trực tiếp (trung bình $K$ loss lớn nhất) so với $\min_\xi$ của Eq. 2, và so với Eq. 2 tính tại $\xi$ = $\alpha$-quantile, tại một $\theta$ ngẫu nhiên | sai khác $4\cdot10^{-16}$ |
| Eq. 5 (Mệnh đề 3) | Dựng trọng số task $\bar q \in Q_\alpha$ từ nghiệm CVaR $\bar\theta$; $\bar q$ chính là dual variables của Eq. 2. Giải lại best response $\theta^\star(\bar q)$ của meta-learner từ $\theta = 0$ | $\lVert\theta^\star(\bar q)-\bar\theta\rVert \le 8\cdot10^{-6}$; giá trị leader nhận được kém $\mathrm{CVaR}_\alpha(\bar\theta)$ tối đa $5\cdot10^{-7}$, tức $(\bar q, \bar\theta)$ là cân bằng của Eq. 5 trong sai số của bộ giải |
| Algorithm 1 (Mệnh đề 4) | Gradient trung bình trên $T_{hard}$ so với gradient của $\mathrm{CVaR}_\alpha$ tính bằng central finite difference | sai khác $6\cdot10^{-10}$ |
| Theorem 1 (Mệnh đề 5) | Cận $4G^2/(\mu^2t)$ của Algorithm 1 với $\eta_t = 1/(\mu t)$, $t$ từ 2 đến 5000 | đúng với mọi $t$ ở 200/200 lần chạy |

Các sai số còn lại là sai số của bộ giải số (SLSQP, L-BFGS-B) và của finite difference, không phải sai lệch so với lý thuyết.

**Algorithm 1 với $\eta$ cố định.** Algorithm 1 trong bài nhận learning rate $\eta$ cố định. Hình trong notebook cho thấy với $\eta$ cố định, $\lVert\theta_t-\bar\theta\rVert^2$ dừng ở một mức sàn; chỉ với $\eta_t = 1/(\mu t)$ nó mới giảm theo cận của Mệnh đề 5.

**Phạm vi.**
- Kết quả chỉ áp dụng cho phần $\theta$ của Theorem 1, trong chế độ lồi mạnh, với bước giảm dần. Mạng nơ-ron không thỏa giả thiết lồi mạnh.
- Theorem 1 còn phát biểu $T_{hard}$ hội tụ về $T^\star_{hard}$. Phần đó không thuộc điểm mạnh này. Tại cân bằng, $\bar q$ đặt trọng số phân số lên các task có loss bằng ngưỡng, nên không có một tập $T^\star_{hard}$ cố định.

---

## 3. Tính tổng quát: bền hơn khi task mục tiêu lệch phân phối

**Vấn đề.** Bài báo nêu hạn chế thứ hai của các phương pháp trước là "distribution shift vulnerability": khi task mục tiêu khác phân phối lúc meta-train, hiệu năng giảm mạnh. Một dạng shift rất thực tế là *tỉ lệ* task khó thay đổi. Ví dụ, lúc meta-train chỉ 20 % task là khó, nhưng lúc dùng lại gặp nhiều task khó hơn.

**Lập luận.** Không cần mệnh đề mới, đây là hệ quả trực tiếp của Mệnh đề 1.
- Mô hình theo trung bình (ERM) dồn sức vào nhóm task đông. Nó tốt trên task điển hình nhưng kém trên task khó. Vì vậy target càng nhiều task khó, loss càng tăng nhanh.
- Mô hình theo CVaR được huấn luyện trên nhóm task tệ nhất. Nó chấp nhận kém hơn một chút trên task điển hình để không bị bỏ xa trên task khó. Vì vậy loss gần như không đổi khi tỉ lệ task khó thay đổi.
- Loss trên một target có tỉ lệ task khó $p$ là $(1-p)\cdot$ loss nhóm điển hình $+\ p\cdot$ loss nhóm khó, tức một đường thẳng theo $p$. Hai đường của ERM và CVaR cắt nhau tại một điểm $p^\star$. Khi target có nhiều task khó hơn $p^\star$, CVaR thắng.

### Kiểm chứng (notebook, mục 3; 26 setting × 50 seed)

**Cách đo.** Dùng lại đúng các mô hình đã huấn luyện ở mục 1, không huấn luyện thêm.
- Task test được chia làm hai nhóm, "khó" và "điển hình":
  - với họ tổng hợp, nhóm khó là nhóm task thiểu số;
  - với HPO-B, không có nhóm dựng sẵn, nên nhóm khó là 20 % dataset test có loss cao nhất, tính theo trung bình loss của *cả hai* mô hình. Cách chia như nhau cho ERM và CVaR.
- **Độ dốc** là loss tăng thêm khi target đi từ toàn task điển hình ($p = 0$) sang toàn task khó ($p = 1$). Độ dốc nhỏ nghĩa là ít nhạy với shift.
- **Điểm cắt $p^\star$** là tỉ lệ task khó mà từ đó CVaR tốt hơn ERM.
- "Giữ" nghĩa là cả hai điều sau có ý nghĩa thống kê (Wilcoxon theo cặp, hiệu chỉnh Holm trên 26 setting):
  - độ dốc của CVaR nhỏ hơn của ERM;
  - khi target toàn task khó, CVaR có loss thấp hơn.

| Setting | Độ dốc ERM → CVaR (trung vị) | $p^\star$ (trung vị) | Δ loss khi target toàn task khó | Δ loss khi target toàn task điển hình | Kết luận |
|---|---|---|---|---|---|
| `forrester_mirror` (gốc, train 20 % khó) | 0.362 → 0.019 | 40 % | $-27.4\%$ (50/50 seed) | $+36.9\%$ | giữ |
| `forrester_shift` | 0.318 → 0.019 | 40 % | $-25.7\%$ | $+31.2\%$ | giữ |
| `branin_mirror` | 0.068 → 0.005 | 65 % | $-3.4\%$ | $+7.4\%$ | giữ |
| `hartmann3_mirror` | 0.254 → 0.005 | 45 % | $-16.0\%$ | $+19.5\%$ | giữ |
| gốc, train 10 % / 30 % khó | 0.552 → 0.049 / 0.222 → 0.010 | 32 % / 49 % | $-37.7\%$ / $-16.7\%$ | $+48.0\%$ / $+24.6\%$ | giữ |
| gốc, $\alpha$ = 0.7 / 0.9; $M$ = 20 / 200 | độ dốc CVaR 0.016–0.025 so với 0.36 | 40–43 % | $-26\%$ đến $-27\%$ | $+35\%$ đến $+39\%$ | giữ |
| HPO-B, 14 search space | giảm ở mọi space; hơn 10 lần ở 10/14 space, ít nhất ở 5636 và 5859 (khoảng 1.5–2 lần) | 26–79 % | $-0.6\%$ đến $-13.4\%$ | $+1.3\%$ đến $+38.7\%$ | giữ |
| HPO-B 7607 và 7609 | 0.036 → 0.010 và 0.038 → 0.013 | 95 % và không cắt | $-0.2\%$ và $+0.2\%$ | $+3.9\%$ và $+4.0\%$ | không có ý nghĩa |

**Đọc kết quả.**
- Ở mọi setting, kể cả hai setting không đạt ý nghĩa, đường loss của CVaR phẳng hơn hẳn của ERM. Trên setting gốc, độ dốc giảm khoảng 19 lần: khi target chuyển từ toàn task điển hình sang toàn task khó, loss của CVaR chỉ tăng 0.02, còn của ERM tăng 0.36.
- Điểm cắt $p^\star$ trên dữ liệu tổng hợp là 32–65 %, tức khoảng gấp đôi tỉ lệ task khó lúc train. Trên HPO-B, $p^\star$ trải rộng hơn (26–79 %).
- Hình trong notebook vẽ loss theo tỉ lệ task khó cho 4 họ tổng hợp và 2 search space HPO-B, có dải tin cậy 95 %.

**Phạm vi.**
- CVaR **không** tốt hơn khi target giống hoặc dễ hơn lúc train. Dưới $p^\star$, ERM thắng. Điểm mạnh này là về *độ bền* khi target lệch về phía task khó, không phải về hiệu năng trung bình.
- Shift được xét ở đây chỉ là thay đổi tỉ lệ giữa các loại task đã thấy lúc train. Nó không bao gồm loại task hoàn toàn mới.
- Với HPO-B, nhóm khó được xác định sau khi xem loss test của cả hai mô hình. Cách chia này công bằng giữa hai mô hình, nhưng không phải một nhóm định nghĩa trước.
- Như điểm mạnh 1, bằng chứng là loss phân loại của meta-learner, chưa phải regret của Bayesian optimization.

---

## Những gì không được tính là điểm mạnh

- **Số liệu trong bài báo.** Code của tác giả có lỗi, nên không dùng.
- **Bất biến thang đo** (Mệnh đề 2). Trọng số Eq. 3 chỉ bất biến affine, ngang với chuẩn hóa theo task. Mệnh đề này chỉ là điều kiện cần cho Mệnh đề 1.
- **k-DPP kernel chéo ở mức mẫu.** Với kernel chéo, xác suất chọn $q_{t,i}$ mà Eq. 6 cần tính được chính xác trong $O(n\cdot k)$, so với $O(n^3)$ của k-DPP kernel tổng quát (Kulesza & Taskar 2011; DPP-BBO, Nava et al. 2022). Tuy vậy, kernel chéo không tạo "diversity" như bài viết. Trong ablation của nhóm, bật riêng mức mẫu còn làm loss held-out *tăng* so với MALIBO. Vì vậy phần này chỉ là một chi tiết cài đặt hợp lý, không tính là điểm mạnh.
- **Chi phí một bước meta-training so với MALIBO.** Đếm số phép tính cho tỉ số khoảng 0.41, nhưng với mạng nhỏ như trong bản tái lập (độ rộng 64), chi phí cố định của k-DPP làm một bước chậm hơn. Kết quả không nhất quán giữa các chế độ, nên không tính.
- **Phần $q$ của Định lý 1 và các kết quả cho mạng nơ-ron.** Không chứng minh được trong chế độ giả thiết của bài: tập $T_{hard}$ không hội tụ (mục 2), và mạng nơ-ron không lồi mạnh.

## Tài liệu tham khảo

- Pan, J., Falkner, S., Berkenkamp, F., Vanschoren, J. (2024). MALIBO: Meta-learning for likelihood-free Bayesian optimization. ICML.
- Perrone, V., Jenatton, R., Seeger, M., Archambeau, C. (2018). Scalable hyperparameter transfer learning (ABLR). NeurIPS.
- Wistuba, M., Grabocka, J. (2021). Few-shot Bayesian optimization with deep kernel surrogates (FSBO). ICLR.
- Collins, L., Mokhtari, A., Shakkottai, S. (2020). Task-robust model-agnostic meta-learning (TR-MAML). NeurIPS.
- Wang, Q., Lv, Y., et al. (2023). A simple yet effective strategy to robustify the meta learning paradigm (DR-MAML). NeurIPS.
- Lv, Y., Wang, Q., et al. (2024). Theoretical investigations and practical enhancements on tail task risk minimization in meta learning. NeurIPS.
- Nava, E., Mutný, M., Krause, A. (2022). Diversified sampling for batched Bayesian optimization with determinantal point processes (DPP-BBO). AISTATS.
- Kulesza, A., Taskar, B. (2011). k-DPPs: Fixed-size determinantal point processes. ICML.
- Rockafellar, R. T., Uryasev, S. (2000). Optimization of conditional value-at-risk. Journal of Risk.

## Chạy lại

Mở `strengths.ipynb` bằng Jupyter hoặc PyCharm, chọn interpreter `.venv` của dự án, rồi chạy toàn bộ notebook. Notebook trên nhánh này đã được chạy sẵn, nên kết quả hiển thị ngay khi xem trên GitHub. Mỗi lần chạy toàn bộ với W&B bật sẽ tạo thêm 64 run mới; đặt `WANDB_MODE=disabled` nếu chỉ muốn xem kết quả.

Để log lên W&B:
1. Cài `wandb` vào `.venv` và đăng nhập (`wandb login`).
2. Team (`phuochcmusfit-university-of-science-hcm-vnu`) và project (`metagamebo-midterm-2026`) được đặt sẵn ở ô code đầu tiên của notebook.
3. Chạy lại toàn bộ notebook.

Mục 5 của notebook log kết quả, không tính thêm gì. Mỗi setting thành một run, gom theo group `strength-1`, `strength-2`, `strength-3`, có tag `strengths`. Mỗi run có:
- config là setting đó;
- notes: một câu tóm tắt kết quả;
- panel `giai_thich`: phát biểu được kiểm, setting, kết quả, tiêu chí kết luận và ý nghĩa từng cột;
- bảng `per_seed`;
- summary gồm các số của bảng trong notebook, cờ `holds` và cột `verdict`.

Run `strengths/summary` có panel `tong_quan` cho cả ba điểm mạnh, bảng tổng hợp và ba hình có caption. Đặt `WANDB_MODE=offline` để log ra đĩa rồi `wandb sync` sau.
