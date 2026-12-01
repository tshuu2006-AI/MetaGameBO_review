# Điểm mạnh của MetaGameBO (AAAI-26): chứng minh và kiểm chứng

Tài liệu này nêu các điểm mạnh của MetaGameBO về ý tưởng, lý thuyết và phương pháp luận, và so sánh với các công trình trước. Mỗi điểm có:
- một chứng minh tường minh, ngay trong README này;
- một phép kiểm bằng code trong [`strengths.ipynb`](strengths.ipynb).

**Không dùng số liệu của bài báo làm bằng chứng.** Code công bố của tác giả có lỗi, nên các con số trong bài không tin được. Bằng chứng ở đây chỉ gồm ba loại:
- chứng minh toán học;
- phép kiểm tự chứa trong notebook;
- số đo của chính nhóm trong bản tái lập. Các số này được ghi rõ nguồn và nằm trong `report/`, không có trên nhánh này.

**Notebook.**
- Chỉ cần `numpy`, `scipy`, `matplotlib` và `torch`; không đọc dữ liệu hay code nào khác của dự án.
- Chạy hết khoảng 1 phút trên CPU 4 luồng. Bộ nhớ đỉnh đo được là 0.85 GB.
- Seed cố định. Chỉ các con số thời gian thay đổi theo máy.

## Tóm tắt

| | Điểm mạnh | So với công trình trước | Chứng minh | Kiểm chứng |
|---|---|---|---|---|
| 1 | **Ý tưởng:** meta-train mô hình likelihood-free cho Bayesian optimization theo CVaR của loss giữa các task, thay vì loss trung bình | MALIBO (Pan et al. 2024), ABLR (Perrone et al. 2018) và FSBO (Wistuba & Grabocka 2021) tối ưu loss trung bình trên các task. Tối ưu đuôi của phân phối loss theo task đã có trong few-shot meta-learning (TR-MAML, Collins et al. 2020; DR-MAML, Wang et al. 2023; Lv et al. 2024), nhưng chưa có trong meta-learning cho Bayesian optimization. | Mệnh đề 1, 2 | Notebook mục 1, 30 seed |
| 2 | **Lý thuyết:** trò chơi mức task (Eq. 5) có cân bằng trùng với nghiệm CVaR, Algorithm 1 là projected subgradient descent trên CVaR, và phần θ của Định lý 1 đúng | Kết quả hội tụ của TR-MAML dành cho trường hợp xấu nhất (max trên các task). Ở đây là CVaR, nằm giữa trung bình và xấu nhất. | Mệnh đề 3, 4, 5 | Notebook mục 2, 10 seed |
| 3 | **Phương pháp luận:** k-DPP kernel chéo cho xác suất chọn chính xác, nên hiệu chỉnh importance sampling không chệch, với chi phí O(n·k) | k-DPP kernel tổng quát, chẳng hạn kernel GP posterior của DPP-BBO (Nava et al. 2022), cần phân rã trị riêng O(n³) | Mệnh đề 6 | Notebook mục 3 |
| 4 | **Phương pháp luận:** mỗi bước meta-training cần khoảng 0.41 lần số phép tính của MALIBO | Mỗi bước MALIBO forward và backward trên toàn bộ dữ liệu | Mệnh đề 7 | Notebook mục 4, cộng thời gian chạy thật của nhóm |

**Ký hiệu.**
- Có $M$ task meta-training. Task $i$ có loss $L_i(\theta)$, mức tin cậy là $\alpha$.
- Đặt $K = (1-\alpha)M$ và giả sử $K$ là số nguyên.
- Tập bất định của CVaR là $Q_\alpha = \lbrace q \in \mathbb{R}^M : q_i \ge 0,\ \sum_i q_i = 1,\ q_i \le 1/K \rbrace$.
- Ký hiệu $f(\theta, q) = \sum_i q_i L_i(\theta)$.

**Bài toán thử (toy) trong notebook.**
- Mỗi seed tạo 50 task meta-training thuộc họ hàm Forrester, trong đó 40 task "điển hình" và 10 task "lật" ($x \to 1-x$). Nhóm task lật là nhóm thiểu số khó.
- Tham số $A, B, C$ được lấy ngẫu nhiên, thang đo của $y$ trải từ $10^{-2}$ đến $10^{3}$. Mỗi task có 64 điểm.
- Nhãn likelihood-free là $z = 1$ khi $y$ thuộc 20 % nhỏ nhất. Trọng số theo Eq. 3, cân bằng hai lớp.
- Meta-learner là một classifier logistic dùng chung trên 12 đặc trưng RBF, có ridge $\mu = 0.05$. Loss là weighted binary cross-entropy và $\mu$-strongly convex, đúng giả thiết của bài.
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

### Kiểm chứng (notebook, mục 1)

- **Mệnh đề 1.** Trên 20 000 nhóm task ngẫu nhiên có cỡ ít nhất 10, trung bình lớn nhất là 1.981, nhỏ hơn CVaR là 2.026.
- **Mệnh đề 2.**
  - Nhãn giống hệt khi $y \to 3.7y-12$, $y \to 10^4y+5$ và $y \to y^3$.
  - Trọng số sai khác tối đa $1.6\cdot10^{-15}$ dưới hai biến đổi affine, nhưng sai khác tới 0.72 dưới $y^3$.

**Huấn luyện theo trung bình và theo CVaR, 30 seed độc lập.**
- Theo trung bình là empirical risk minimization, đúng mục tiêu của MALIBO. Theo CVaR là $\min_\theta \mathrm{CVaR}_{0.8}$, giải chính xác bằng dạng epigraph của Eq. 2.
- Mỗi seed có 50 task train mới và 200 task test mới, trong đó 20 % là task lật.
- Trong bảng, cột trung bình là trung bình trên 30 seed. Cột thay đổi tương đối ghi trung bình ± sai số chuẩn. Kiểm định là Wilcoxon theo cặp.

| Loss test (weighted binary cross-entropy) | Theo trung bình | Theo CVaR | Thay đổi tương đối | Số seed CVaR tốt hơn | p |
|---|---|---|---|---|---|
| Nhóm task lật | 0.746 | **0.543** | $-27.2\% \pm 0.2\%$ | 30/30 | $1.9\cdot10^{-9}$ |
| CVaR 0.8 trên task test | 0.748 | **0.560** | $-25.1\% \pm 0.2\%$ | 30/30 | $1.9\cdot10^{-9}$ |
| Trung bình | **0.453** | 0.524 | $+15.7\% \pm 0.2\%$ | 0/30 | $1.9\cdot10^{-9}$ |
| Nhóm điển hình | **0.380** | 0.519 | $+36.8\% \pm 0.4\%$ | 0/30 | $1.9\cdot10^{-9}$ |

Kết quả nhất quán trên cả 30 seed. Giá trị $p = 1.9\cdot10^{-9}$ là nhỏ nhất có thể với 30 cặp. Trên task test mới, CVaR giảm loss của nhóm khó 27 %. Cái giá phải trả là loss trung bình tăng 16 % và loss của nhóm điển hình tăng 37 %. Đây đúng là đánh đổi mà Mệnh đề 1 mô tả, không phải một cải thiện miễn phí.

**Bằng chứng từ bản tái lập của nhóm** (`report/tables/tab_ablation_remake.tex`, Forrester, 5 seed). Bật riêng mức task giảm loss held-out so với MALIBO ở cả hai cách gán nhãn:
- nhãn LFBO: $-10\%$ (Average) và $-15\%$ (CVaR);
- Eq. 3 như bài viết: $-26\%$ và $-29\%$.

**Phạm vi.**
- Bằng chứng trên là về loss của meta-learner. Trên bài toán Bayesian optimization thật, bản remake đầy đủ tìm ra tối ưu sớm hơn MALIBO trên HPOBench (trung vị 98 so với 186.5 bước, $p = 5.1\cdot10^{-5}$). Tuy vậy, kết quả này không tách riêng được cho mức task, và không lặp lại được trên NAS-Bench-201 và HPO-B.
- Khi các task nguồn đồng nhất, CVaR chỉ làm tăng loss trung bình mà không được gì.

---

## 2. Lý thuyết: trò chơi mức task đặt đúng, và phần θ của Định lý 1 chứng minh được

**Giả thiết của bài.**
- Mỗi $L_i$ là $\mu$-strongly convex và $L_L$-Lipschitz theo $\theta$.
- $\Theta$ và $Q_\alpha$ là tập compact. Ta giả sử thêm $\Theta$ lồi, để phép chiếu lên $\Theta$ được định nghĩa.

### Mệnh đề 3 — Cân bằng Stackelberg của Eq. 5 là nghiệm của CVaR minimization

Đặt $\Phi(\theta) = \max_{q\in Q_\alpha} f(\theta,q)$ và $V(q) = \min_{\theta\in\Theta} f(\theta,q)$. Khi đó $\max_q V(q) = \min_\theta \Phi(\theta)$. Hơn nữa, với mọi $q^\star \in \arg\max V$, phản ứng tốt nhất $\theta^\star(q^\star)$ trùng với nghiệm duy nhất $\bar\theta$ của $\min_\theta \mathrm{CVaR}_\alpha$.

*Chứng minh.*
- $f$ lồi theo $\theta$, tuyến tính theo $q$, và hai tập đều lồi, compact. Định lý minimax của Sion cho $\max_q\min_\theta f = \min_\theta\max_q f = v^\star$.
- Với $q^\star \in \arg\max V$, ta có $f(\bar\theta, q^\star) \le \Phi(\bar\theta) = v^\star = V(q^\star) = \min_\theta f(\theta, q^\star)$. Vậy $\bar\theta$ cực tiểu hóa $f(\cdot, q^\star)$.
- Hàm $f(\cdot, q^\star)$ là $\mu$-strongly convex, nên nghiệm cực tiểu là duy nhất. Vậy $\theta^\star(q^\star) = \bar\theta$. $\blacksquare$

**Hệ quả.** Để task selector làm leader như Eq. 5 không làm sai lệch mục tiêu: lời giải trò chơi chính là meta-learner tối ưu theo CVaR.

### Mệnh đề 4 — Bước cập nhật của Algorithm 1 là một subgradient của CVaR

Đặt $T_{hard}(\theta)$ là tập $K$ task có loss lớn nhất. Khi đó $\frac{1}{K}\sum_{i\in T_{hard}(\theta)} \nabla L_i(\theta) \in \partial\,\Phi(\theta)$.

*Chứng minh.* Theo Mệnh đề 1, phân phối đều trên $T_{hard}(\theta)$ là một nghiệm của $\max_q f(\theta, q)$. Định lý Danskin cho tập compact $Q_\alpha$ nói rằng gradient theo $\theta$ của $f$ tại mọi nghiệm như vậy là một subgradient của $\Phi$. $\blacksquare$

Như vậy "chọn task khó" rồi "đi gradient trên task khó" trong Algorithm 1 chính là projected subgradient descent trên $\Phi = \mathrm{CVaR}_\alpha$.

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

### Kiểm chứng (notebook, mục 2; 10 seed, mỗi seed một bộ 50 task mới)

| Phép kiểm | Kết quả xấu nhất trên 10 seed |
|---|---|
| CVaR tính bằng sắp xếp so với công thức Rockafellar–Uryasev (Eq. 2) | sai khác $4.4\cdot10^{-16}$ |
| Gradient trên top-$K$ task (Danskin) so với sai phân hữu hạn của CVaR | sai khác $4.9\cdot10^{-10}$ |
| min–max − max–min. Max–min được giải bằng projected gradient ascent trên $q$, theo đúng thứ tự leader trước của Eq. 5 | từ $3\cdot10^{-16}$ đến $4.5\cdot10^{-6}$; $\lVert\theta^\star(q^\star)-\bar\theta\rVert \le 3.8\cdot10^{-3}$ |
| Cận $4G^2/(\mu^2t)$ của Algorithm 1 với $\eta_t = 1/(\mu t)$, $t$ từ 2 đến 5000 | đúng với mọi $t$ ở 10/10 seed |
| Tốc độ quan sát được | độ dốc log–log từ $-2.39$ đến $-2.14$, nhanh hơn cận; $\lVert\theta_{5000}-\bar\theta\rVert^2 \le 1.3\cdot10^{-7}$ |
| Đối chứng với $\eta$ cố định (hình trong notebook) | dừng ở một mức sàn, cho thấy bước giảm dần là cần thiết |

**Phạm vi.**
- Kết quả chỉ áp dụng cho phần $\theta$, trong chế độ lồi mạnh, với bước giảm dần. Mạng nơ-ron không thỏa giả thiết lồi mạnh.
- Tập $T_{hard}$ không hội tụ: nó vẫn đổi ở 216 đến 959 trong 1000 bước cuối, tùy seed. Lý do là tại nghiệm, các task sát ngưỡng có loss bằng nhau, và cân bằng cần trọng số phân số trên các task đó.

---

## 3. k-DPP kernel chéo: lấy mẫu và xác suất chọn chính xác trong O(n·k)

**Đề xuất của bài.** Trong mỗi task khó, chọn $k$ mẫu bằng một k-DPP với kernel $L = \mathrm{diag}(w)$, trong đó $w$ là trọng số mẫu. Gradient được hiệu chỉnh bằng importance sampling theo xác suất chọn.

**So với công trình trước.** k-DPP với kernel tổng quát, chẳng hạn kernel GP posterior trong DPP-BBO, cần phân rã trị riêng $O(n^3)$, rồi thêm $O(nk^2)$ để lấy mẫu (Kulesza & Taskar 2011). Kernel chéo bỏ được cả hai bước này. Về mặt phân phối, k-DPP kernel chéo trùng với *conditional Poisson sampling* trong lý thuyết chọn mẫu (Hájek 1964). Thiết kế này có entropy lớn nhất trong các thiết kế cỡ cố định có cùng xác suất chọn (Chen, Dempster & Liu 1994). Như vậy điểm mạnh không nằm ở một công cụ mới, mà ở việc chọn một thiết kế có xác suất chọn tính chính xác được.

### Mệnh đề 6 — Thuật toán chính xác, thời gian O(n·k), bộ nhớ O(n·k)

Xác suất của tập $S$ có $|S| = k$ là $P(S) = \prod_{i\in S} w_i \,/\, e_k(w_1,\dots,w_n)$, trong đó $e_l$ là đa thức đối xứng sơ cấp bậc $l$. Đặt $E_{l,m} = e_l(w_1,\dots,w_m)$.

1. **Bảng.** $E_{l,m} = \sum_{j \le m} w_j\, E_{l-1,j-1}$. Vì vậy hàng $l$ là tổng tích lũy (`cumsum`) của hàng $l-1$ nhân với $w$. Cả bảng cần $k$ phép `cumsum` độ dài $n$.
2. **Lấy mẫu.** Gọi $j$ là chỉ số lớn nhất trong số $l$ phần tử còn phải chọn, khi các phần tử đều nằm trong $\lbrace 1..m \rbrace$. Khi đó $P(j \le x) = E_{l,x}/E_{l,m}$. Lấy $j$ bằng inverse CDF, rồi lặp lại với $(l-1, j-1)$, tổng cộng $k$ lần.
3. **Xác suất biên.** $\pi_i = w_i \sum_{l=0}^{k-1} e_l(w_1..w_{i-1})\, e_{k-1-l}(w_{i+1}..w_n) \,/\, e_k(w)$, tính từ bảng tiền tố và bảng hậu tố.
4. **Không chệch.** $\hat T = \sum_{i\in S} c_i/\pi_i$ là ước lượng không chệch của $\sum_i c_i$ (Horvitz–Thompson).

*Chứng minh.*
- Ý 1: phân loại mỗi tập con cỡ $l$ của $\lbrace 1..m \rbrace$ theo phần tử lớn nhất $j$. Phần còn lại là một tập con cỡ $l-1$ của $\lbrace 1..j-1 \rbrace$.
- Ý 2: theo ý 1, $P(\text{phần tử lớn nhất} = x) = w_x E_{l-1,x-1}/E_{l,m}$; cộng dồn theo $x$ được $E_{l,x}/E_{l,m}$. Khi đã biết phần tử lớn nhất là $x$, các phần tử còn lại có xác suất tỉ lệ với $\prod w$ trên các tập cỡ $l-1$ của $\lbrace 1..x-1 \rbrace$. Đó đúng là bài toán cũ với $(l-1, x-1)$. Quy nạp theo $l$ cho thấy tập được sinh ra có đúng xác suất $P(S)$.
- Ý 3: $P(i\in S)$ là tổng $P(S)$ trên các tập chứa $i$. Đặt $w_i$ ra ngoài, phần còn lại tách thành tích của đa thức đối xứng trên tiền tố và hậu tố.
- Ý 4: $\mathbb{E}\,\mathbf{1}[i\in S] = \pi_i$, rồi dùng tính tuyến tính của kỳ vọng.
- **Độ phức tạp.**
  - Bảng: $k$ hàng, mỗi hàng $O(n)$, tổng $O(nk)$ thời gian và $(k+1)(n+1)$ số thực bộ nhớ.
  - Lấy mẫu: $k$ lần tìm trên một hàng đơn điệu. Tìm nhị phân tốn $O(k\log n)$; notebook dùng phép so sánh vector, tốn $O(nk)$.
  - Xác suất biên: hai bảng cộng một tổng $k$ số hạng cho mỗi $i$, tổng $O(nk)$.
  - Mỗi hàng được chia cho phần tử cuối của nó và lưu thang đo dạng log, nên không tràn số khi $e_k$ rất lớn. $\blacksquare$

Với $k = \rho n$ và $\rho = 0.4$ như bài, chi phí là $O(n^2)$ so với $O(n^3)$ của kernel tổng quát.

### Kiểm chứng (notebook, mục 3)

| Phép kiểm | Kết quả |
|---|---|
| $\pi$ từ quy hoạch động so với vét cạn, 300 bộ $(n \le 12, k, w)$ ngẫu nhiên | sai khác $3.2\cdot10^{-15}$ |
| Xác suất sampler sinh ra mỗi tập, tính lại chính xác, so với $P(S)$; 200 bộ $(n \le 10)$ | sai khác $2.2\cdot10^{-16}$ |
| Chính code lấy mẫu: 40 kiểm định chi-square, mỗi lần 50 000 mẫu trên 210 tập | 5 % có $p<0.05$ (đúng mức kỳ vọng); kiểm định KS cho "p-value phân phối đều": $p = 0.34$ |
| $n = 300$, $k = 120$: tần suất Monte Carlo so với $\pi$ | $\sum\pi = 120$ chính xác; z-score lớn nhất 3.59, dưới ngưỡng Bonferroni 3.76 cho 300 phép kiểm |
| Ước lượng Horvitz–Thompson của *gradient* đầy đủ, 20 task, 20 000 mẫu mỗi task, kiểm định Hotelling | 5 % có $p<0.05$; KS: $p = 0.68$. Không phát hiện độ chệch |
| Sai số tương đối của gradient ước lượng, trung vị 20 task | 0.41 với k-DPP và $w/\pi$, so với 0.59 khi lấy tập con đều rồi nhân $n/k$ |

**Thời gian và bộ nhớ.** Cột k-DPP chéo gồm cả lấy mẫu lẫn tính $\pi$. Cột đối chứng chỉ tính riêng bước phân rã trị riêng mà kernel tổng quát bắt buộc phải làm.

| $n$ | $k$ | k-DPP chéo (s) | Chia cho $n\cdot k$ (ns) | `eigh` $n\times n$ (s) | Chia cho $n^3$ (ns) | Bảng (MB) |
|---|---|---|---|---|---|---|
| 256 | 102 | 0.0020 | 77 | 0.0037 | 0.22 | 0.2 |
| 512 | 204 | 0.0050 | 48 | 0.0149 | 0.11 | 0.8 |
| 1024 | 409 | 0.0145 | 35 | 0.0731 | 0.07 | 3.2 |
| 2048 | 819 | 0.0528 | 32 | 0.6174 | 0.07 | 12.8 |

Thời gian chia cho $n\cdot k$ không tăng theo $n$, khớp với $O(nk)$; ở $n$ nhỏ, chi phí gọi hàm cố định chiếm phần lớn. Thời gian `eigh` chia cho $n^3$ ổn định quanh 0.07 ns. Ở $n = 2048$, k-DPP chéo nhanh hơn 12 lần so với riêng bước phân rã trị riêng.

**Phạm vi.**
- Chi phí thấp có được chính vì kernel là ma trận chéo. Cũng vì vậy, k-DPP này không có lực đẩy giữa các mẫu giống nhau, tức không có "diversity" như DPP-BBO.
- Đây là điểm mạnh về tính đúng và chi phí, không phải về độ chính xác của meta-learner. Trong ablation của nhóm (`report/tables/tab_ablation_remake.tex`), bật riêng mức mẫu làm loss held-out *tăng* so với MALIBO ($+33\%$ / $+4\%$ với nhãn LFBO).

---

## 4. Chi phí một bước meta-training thấp hơn MALIBO

### Mệnh đề 7 — Số phép tính một bước

Gọi:
- $N = \sum_i n_i$ là tổng số mẫu;
- $c$ là chi phí forward cho một mẫu, và $\beta c$ là chi phí backward ($\beta \approx 2$ với MLP);
- $\rho = k/n$ là tỉ lệ mẫu được chọn trong một task.

Khi đó:
- MALIBO: $C_{\text{MALIBO}} = (1+\beta)\,cN$.
- MetaGameBO: $C_{\text{MG}} = cN + (1+\beta)\,c\,(1-\alpha)\rho N + O\big((1-\alpha)M\,n\,k\big) + O(M)$.

Vì vậy
$$\frac{C_{\text{MG}}}{C_{\text{MALIBO}}} = \frac{1}{1+\beta} + (1-\alpha)\rho + O\!\left(\frac{(1-\alpha)\,k}{(1+\beta)\,c}\right).$$
Với $\beta = 2$, $\alpha = 0.8$ và $\rho = 0.4$, tỉ số là $1/3 + 0.08 \approx 0.41$, cộng một số hạng không đáng kể khi chi phí mạng cho một mẫu $c$ lớn hơn nhiều so với $k$.

*Chứng minh.* Đếm từng bước trong vòng lặp của MetaGameBO:
1. Leader cần loss của mọi task, tức một lần forward không gradient trên $N$ mẫu, tốn $cN$. Chọn top-$K$ bằng `argpartition` tốn $O(M)$ (Mệnh đề 1).
2. Follower chạy k-DPP trên $(1-\alpha)M$ task khó, mỗi task tốn $O(nk)$ (Mệnh đề 6).
3. Forward và backward chỉ chạy trên $(1-\alpha)M$ task, mỗi task $k = \rho n$ mẫu, tức $(1-\alpha)\rho N$ mẫu.

Chia cho $C_{\text{MALIBO}}$ ta được công thức trên. $\blacksquare$

**Giới hạn dưới.** Vì cần forward trên toàn bộ dữ liệu, tỉ số không thể nhỏ hơn $1/(1+\beta) \approx 1/3$. Nói cách khác, một bước nhanh hơn tối đa khoảng 3 lần.

### Kiểm chứng (notebook, mục 4)

Mô hình: MLP 3 lớp ẩn, 50 task × 400 mẫu, $\alpha = 0.8$, $\rho = 0.4$; đo thời gian trung vị của một bước trên CPU 4 luồng.
- Cột "mạng": thay k-DPP bằng một tập con đều cùng cỡ, để tách riêng chi phí của mạng.
- Cột "đầy đủ": một bước MetaGameBO thật, gồm k-DPP chính xác và trọng số $w/\pi$.

| Độ rộng lớp ẩn | Số tham số | Tỉ số FLOPs (Mệnh đề 7) | Tỉ số thời gian, phần mạng | Tỉ số thời gian, bước đầy đủ |
|---|---|---|---|---|
| 64 | 9 025 | 0.42 | 0.40 | 3.15 |
| 256 | 134 401 | 0.41 | 0.51 | 0.69 |
| 512 | 530 945 | 0.41 | 0.44 | 0.50 |

- Phần mạng khớp với dự đoán của Mệnh đề 7, trong khoảng 0.40 đến 0.51.
- k-DPP bằng numpy tốn khoảng 15 ms một bước cho 10 task, dù chỉ có 6.4 triệu phép tính. Thời gian này chủ yếu là chi phí gọi hàm của vòng lặp $k = 160$ bước. Với mạng nhỏ (độ rộng 64, mỗi bước MALIBO chỉ 6 ms), chi phí này lấn át, và một bước MetaGameBO chậm hơn 3 lần. Với mạng từ độ rộng 256 trở lên, MetaGameBO nhanh hơn.

**Bằng chứng từ bản tái lập của nhóm** (`report/tables/tab_runtime.tex`, Kaggle, trung vị). Thời gian meta-training của bản remake so với MALIBO:

| Benchmark | Remake (s) | MALIBO (s) | Tỉ số |
|---|---|---|---|
| HPOBench | 135 | 166 | 0.81 |
| NAS-Bench-201 | 116 | 121 | 0.96 |
| HPO-B | 87 | 141 | 0.62 |

Các tỉ số này cao hơn 0.41, vì bản remake còn có các chi phí cố định khác như ước lượng KDE cho ngưỡng CVaR và regulariser.

**Phạm vi.**
- Mệnh đề 7 nói về chi phí *một bước*. Gradient trên ít mẫu hơn thì nhiễu hơn, nên số bước cần để đạt cùng độ chính xác có thể khác. Mệnh đề không nói gì về tổng thời gian để hội tụ.
- Pha Bayesian optimization trên task mục tiêu giữ nguyên như MALIBO, nên chi phí ở pha đó bằng nhau.

---

## Những gì không được tính là điểm mạnh

- **Số liệu trong bài báo.** Code của tác giả có lỗi, nên không dùng.
- **Bất biến thang đo** (Mệnh đề 2). Trọng số Eq. 3 chỉ bất biến affine, ngang với chuẩn hóa theo task. Mệnh đề này chỉ là điều kiện cần cho Mệnh đề 1.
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
- Hájek, J. (1964). Asymptotic theory of rejective sampling with varying probabilities from a finite population. Annals of Mathematical Statistics.
- Chen, X.-H., Dempster, A. P., Liu, J. S. (1994). Weighted finite population sampling to maximize entropy. Biometrika.
- Rockafellar, R. T., Uryasev, S. (2000). Optimization of conditional value-at-risk. Journal of Risk.

## Chạy lại

Mở `strengths.ipynb` bằng Jupyter hoặc PyCharm, chọn interpreter `.venv` của dự án, rồi chạy toàn bộ notebook. Notebook trên nhánh này đã được chạy sẵn, nên kết quả hiển thị ngay khi xem trên GitHub.
