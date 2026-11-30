# Ba điểm mạnh của MetaGameBO (AAAI-26)

Tài liệu này nêu ba điểm mạnh của bài báo MetaGameBO, lần lượt về ý tưởng, lý thuyết và phương pháp luận. Mỗi điểm đều có hai phần:

- một chứng minh tường minh, trình bày ngay bên dưới;
- một phép kiểm bằng code trong [`strengths.ipynb`](strengths.ipynb).

Notebook tự chứa: chỉ cần `numpy`, `scipy` và `matplotlib`, không đọc dữ liệu hay code nào khác của dự án. Chạy toàn bộ mất khoảng 15 giây trên CPU. Seed được cố định; chỉ các con số thời gian thay đổi theo máy.

| | Điểm mạnh | Chứng minh | Kiểm bằng code |
|---|---|---|---|
| 1 | **Ý tưởng:** tối ưu CVaR của loss theo task, đặt trên loss phân loại của likelihood-free Bayesian optimization | Mệnh đề 1, 2 | Notebook, mục 1 |
| 2 | **Lý thuyết:** bài toán mức task (Eq. 5) đặt đúng; phần θ của Định lý 1 đúng trong chế độ giả thiết của bài | Mệnh đề 3, 4, 5 | Notebook, mục 2 |
| 3 | **Phương pháp luận:** chọn task và chọn mẫu đều tính chính xác được, với chi phí thấp | Mệnh đề 1, 6 | Notebook, mục 3 |

**Ký hiệu.**
- Có $M$ task meta-training. Task $i$ có loss $L_i(\theta)$, mức tin cậy là $\alpha$.
- Đặt $K = (1-\alpha)M$ và giả sử $K$ là số nguyên.
- Tập bất định của CVaR là
  $$Q_\alpha = \lbrace q \in \mathbb{R}^M : q_i \ge 0,\ \textstyle\sum_i q_i = 1,\ q_i \le 1/K \rbrace.$$
- Ký hiệu $f(\theta, q) = \sum_i q_i L_i(\theta)$.

**Bài toán thử dùng trong notebook.**
- 50 task meta-training thuộc họ hàm Forrester. Tham số $A, B, C$ được lấy ngẫu nhiên, thang đo của $y$ trải từ $10^{-2}$ đến $10^{3}$.
- Trong đó có 40 task "điển hình" và 10 task "lật" ($x \to 1-x$, tối ưu nằm ở phía bên kia). Đây là nhóm thiểu số khó.
- Mỗi task có 64 điểm. Nhãn likelihood-free là $z = 1$ khi $y$ thuộc 20 % nhỏ nhất. Trọng số theo Eq. 3, sau đó cân bằng hai lớp.
- Meta-learner là một classifier logistic dùng chung, trên 12 đặc trưng RBF của $x$, có ridge $\mu = 0.05$. Như vậy loss là $\mu$-strongly convex, đúng giả thiết của bài.
- Mức tin cậy $\alpha = 0.8$, tức $K = 10$.

---

## 1. Ý tưởng: tối ưu đuôi của phân phối loss theo task

**Bài báo đề xuất gì.** Bài báo chỉ ra rằng meta-learning cho Bayesian optimization thường tối ưu loss trung bình, nên dễ hỏng trên những task hiếm nhưng khó. Đề xuất của bài là tối ưu CVaR của loss theo task (Eq. 1, 2, 5): mỗi vòng chỉ huấn luyện trên phần đuôi gồm các task có loss cao. Có hai lý do khiến ý tưởng này đúng chỗ.

### Mệnh đề 1 — CVaR chặn trên mọi nhóm task đủ lớn

Ta có hai khẳng định:
1. $\mathrm{CVaR}_\alpha = \max_{q \in Q_\alpha} \sum_i q_i L_i$ bằng trung bình của $K$ loss lớn nhất.
2. Với mọi nhóm task $S$ có $|S| \ge K$:
$$\frac{1}{|S|}\sum_{i\in S} L_i \;\le\; \mathrm{CVaR}_\alpha .$$

*Chứng minh.*
- Khẳng định 1: $\sum_i q_i L_i$ là hàm tuyến tính trên $Q_\alpha$. Nếu chuyển khối lượng từ một task có loss nhỏ hơn sang một task có loss lớn hơn còn chưa chạm trần $1/K$, giá trị không giảm. Vì vậy nghiệm tối ưu đặt đúng $1/K$ lên $K$ loss lớn nhất.
- Khẳng định 2: phân phối đều trên $S$, tức $q_i = 1/|S|$ với $i \in S$, có $q_i \le 1/K$, nên thuộc $Q_\alpha$. Theo khẳng định 1, giá trị của nó không vượt quá $\mathrm{CVaR}_\alpha$. $\blacksquare$

**Hệ quả.** Tối ưu CVaR là tối ưu một cận trên chung cho loss trung bình của *mọi* nhóm chiếm ít nhất $(1-\alpha)$ số task, mà không cần biết trước các nhóm đó là gì. Tối ưu trung bình chỉ kiểm soát được trung bình của toàn bộ.

### Mệnh đề 2 — Loss phân loại làm các task so sánh được với nhau

CVaR giữa các task chỉ có nghĩa khi loss của các task cùng một thang đo. Theo Mệnh đề 1, mức task chính là cơ chế chọn task theo loss.

Đặt nhãn $z_j = \mathbf{1}[y_j \le y_{th}]$, trong đó $y_{th}$ là một thống kê thứ tự của $y$. Ta có hai khẳng định:
1. **Nhãn $z$ không đổi** khi thay $y$ bằng $g(y)$, với $g$ là bất kỳ hàm tăng ngặt nào.
2. **Trọng số Eq. 3 sau khi cân bằng lớp không đổi** khi thay $y$ bằng $ay+b$, với $a>0$. Ở đây, cân bằng lớp nghĩa là chuẩn hóa để tổng trọng số mỗi lớp bằng $n/2$.

*Chứng minh.*
- Khẳng định 1: $g$ giữ nguyên thứ tự, nên $g(y_{th})$ là đúng thống kê thứ tự đó của $g(y)$. Do đó $y_j \le y_{th}$ khi và chỉ khi $g(y_j) \le g(y_{th})$.
- Khẳng định 2: với lớp tốt, $(ay_{th}+b)-(ay_j+b) = a(y_{th}-y_j)$. Hệ số $a$ bị triệt tiêu khi chuẩn hóa trong lớp. Lớp tham chiếu nhận hằng số nên không đổi. $\blacksquare$

**Hệ quả.** Loss của mỗi task, và do đó tập task mà CVaR chọn, không phụ thuộc đơn vị đo của task. Ví dụ, một task báo lỗi theo % và một task báo theo log-loss vẫn so sánh được. Chuẩn hóa $y$ theo từng task, như các phương pháp dựa trên GP vẫn làm, cũng khử được thang đo affine, nhưng không khử được biến đổi tăng phi tuyến. Nhãn likelihood-free khử được cả loại này.

### Kiểm bằng code (notebook, mục 1)

| Phép kiểm | Kết quả |
|---|---|
| Nhãn khi $y \to 3.7y-12$, $y \to 10^4y+5$, $y \to e^{y/s}$, $y \to y^3$ | giống hệt trong cả bốn trường hợp |
| Trọng số Eq. 3 khi biến đổi affine | sai khác lớn nhất $5.4\cdot10^{-11}$ |
| Tương quan Spearman giữa loss và thang đo của task | $-0.11$ với loss phân loại, $+0.99$ với MSE trên $y$ thô |
| Số task lật trong 10 task CVaR chọn | 10/10 với loss phân loại, 2/10 với MSE trên $y$ thô |
| Mệnh đề 1 trên 20 000 nhóm ngẫu nhiên | trung bình lớn nhất $1.979 \le$ CVaR $2.025$ |

**So sánh huấn luyện theo trung bình và theo CVaR.** Loss là weighted BCE; tập test gồm 200 task mới, trong đó 20 % là task lật.

| Tập | Cách huấn luyện | Trung bình | CVaR 0.8 | Task lật | Task điển hình |
|---|---|---|---|---|---|
| Train | Theo trung bình | 0.529 | 0.833 | 0.833 | 0.454 |
| Train | Theo CVaR | 0.578 | **0.608** | **0.597** | 0.573 |
| Test | Theo trung bình | 0.451 | 0.738 | 0.738 | 0.379 |
| Test | Theo CVaR | 0.524 | **0.556** | **0.538** | 0.520 |

Trên task test mới, CVaR giảm loss của nhóm khó 27 % và giảm CVaR 25 %. Đổi lại, loss trung bình tăng 16 %. Đây đúng là đánh đổi mà ý tưởng nhắm tới.

### Bằng chứng từ bản tái lập của nhóm

Các số dưới đây lấy từ báo cáo `report/reproduction_experiments.tex` (bảng ablation của remake và Bảng Wilcoxon). Báo cáo này không nằm trên nhánh này.

- **Ablation trên Forrester, chỉ bật mức task.** Loss held-out giảm so với MALIBO ở cả hai cách gán nhãn:
  - nhãn LFBO: $-10\%$ / $-15\%$ (Average / CVaR);
  - Eq. 3 như viết: $-26\%$ / $-29\%$, khớp con số của bài báo ($-21.7\%$ / $-28.1\%$) trong phạm vi một sai số chuẩn.
- **HPOBench, phương pháp đầy đủ.** Bản remake tìm ra tối ưu sớm hơn MALIBO: trung vị 98 so với 186.5 bước, $p = 5.1\cdot10^{-5}$ (kiểm định Wilcoxon theo cặp). Ở bước 100, regret thấp hơn 22 lần (34/40 cặp, $p = 1.9\cdot10^{-6}$), và tỉ số với MALIBO bằng 0.05, giống bài báo.
  - Kết quả này thuộc về cả phương pháp, không tách riêng được cho mức task.
  - Kết quả không lặp lại được trên NAS-Bench-201 và HPO-B.

---

## 2. Lý thuyết: mức task đặt đúng, và phần θ của Định lý 1 chứng minh được

**Giả thiết của bài.**
- Mỗi $L_i$ là $\mu$-strongly convex và $L_L$-Lipschitz theo $\theta$.
- $\Theta$ và $Q_\alpha$ là tập compact. Ngoài ra ta giả sử thêm $\Theta$ lồi, để phép chiếu lên $\Theta$ được định nghĩa.

Trong chế độ này, khung trò chơi của bài nhất quán với thuật toán, và tốc độ của Định lý 1 cho $\theta$ là đúng.

### Mệnh đề 3 — Cân bằng Stackelberg của Eq. 5 là nghiệm của CVaR minimization

Đặt
$$\Phi(\theta) = \max_{q\in Q_\alpha} f(\theta,q), \qquad V(q) = \min_{\theta\in\Theta} f(\theta,q).$$
Khi đó $\max_q V(q) = \min_\theta \Phi(\theta)$. Hơn nữa, với mọi $q^\star \in \arg\max V$, phản ứng tốt nhất $\theta^\star(q^\star)$ trùng với nghiệm duy nhất $\bar\theta$ của $\min_\theta \mathrm{CVaR}_\alpha$.

*Chứng minh.*
- $f$ lồi theo $\theta$, tuyến tính theo $q$, và hai tập đều lồi, compact. Định lý minimax của Sion cho $\max_q\min_\theta f = \min_\theta\max_q f = v^\star$.
- Lấy $q^\star \in \arg\max V$. Khi đó $f(\bar\theta, q^\star) \le \Phi(\bar\theta) = v^\star = V(q^\star) = \min_\theta f(\theta, q^\star)$, nên $\bar\theta$ cực tiểu hóa $f(\cdot, q^\star)$.
- Hàm $f(\cdot, q^\star)$ là $\mu$-strongly convex, nên nghiệm cực tiểu là duy nhất. Vậy $\theta^\star(q^\star) = \bar\theta$. $\blacksquare$

**Hệ quả.** Trong chế độ này, việc để task selector làm leader như Eq. 5 không làm sai lệch mục tiêu: lời giải trò chơi chính là meta-learner bền vững nhất theo CVaR.

### Mệnh đề 4 — Bước cập nhật của Algorithm 1 là một subgradient của CVaR

Đặt $T_{hard}(\theta)$ là tập $K$ task có loss lớn nhất. Khi đó
$$\frac{1}{K}\sum_{i\in T_{hard}(\theta)} \nabla L_i(\theta) \in \partial\,\Phi(\theta).$$

*Chứng minh.* Theo Mệnh đề 1, phân phối đều trên $T_{hard}(\theta)$ là một nghiệm của $\max_q f(\theta, q)$. Định lý Danskin cho tập compact $Q_\alpha$ nói rằng gradient theo $\theta$ của $f$ tại mọi nghiệm như vậy là một subgradient của $\Phi$. $\blacksquare$

Như vậy hai bước "chọn task khó" và "đi gradient trên task khó" của Algorithm 1 (dòng 5–6 và 11) chính là projected subgradient descent trên $\Phi(\theta) = \mathrm{CVaR}_\alpha$.

### Mệnh đề 5 — Tốc độ hội tụ, phần θ của Định lý 1

Xét bước $\eta_t = 1/(\mu t)$ và phép chiếu lên $\Theta$. Khi đó, với mọi $t \ge 2$,
$$\lVert\theta_t-\bar\theta\rVert^2 \le \frac{4G^2}{\mu^2 t}, \qquad G = L_L .$$
Đây là $O(1/t)$, nên nằm trong $O(\log t / t)$ của Định lý 1.

*Chứng minh.*
1. $\Phi$ là supremum của các hàm $\mu$-strongly convex, nên cũng $\mu$-strongly convex. Với $\theta \in \Theta$ và $g \in \partial\Phi(\theta)$, cộng hai bất đẳng thức của tính lồi mạnh, gồm $\Phi(\bar\theta) \ge \Phi(\theta) + \langle g, \bar\theta-\theta\rangle + \tfrac{\mu}{2}\lVert\theta-\bar\theta\rVert^2$ và $\Phi(\theta) \ge \Phi(\bar\theta) + \tfrac{\mu}{2}\lVert\theta-\bar\theta\rVert^2$ (bất đẳng thức thứ hai có được vì $\bar\theta$ là cực tiểu trên $\Theta$), ta được $\langle g, \theta-\bar\theta\rangle \ge \mu\lVert\theta-\bar\theta\rVert^2$. Ngoài ra $\lVert g\rVert \le G$, vì $g$ là tổ hợp lồi của các $\nabla L_i$.
2. Phép chiếu không làm tăng khoảng cách. Đặt $a_t = \lVert\theta_t-\bar\theta\rVert^2$, ta có
   $$a_{t+1} \le a_t - 2\eta_t\mu a_t + \eta_t^2G^2 = \left(1-\tfrac{2}{t}\right)a_t + \frac{G^2}{\mu^2t^2}.$$
3. Với $t=1$: $a_2 \le G^2/\mu^2 \le 4G^2/(2\mu^2)$.
4. Quy nạp: nếu $a_t \le C/t$ với $C = 4G^2/\mu^2$, thì
   $$a_{t+1} \le \frac{C}{t} - \frac{2C}{t^2} + \frac{C}{4t^2} \le \frac{C}{t} - \frac{C}{t(t+1)} = \frac{C}{t+1}. \qquad\blacksquare$$

### Kiểm bằng code (notebook, mục 2)

| Phép kiểm | Kết quả |
|---|---|
| CVaR tính bằng sắp xếp so với công thức Rockafellar–Uryasev (Eq. 2) | bằng nhau tới $10^{-12}$ |
| Gradient Danskin (top-10 task) so với sai phân hữu hạn | sai khác $2\cdot10^{-10}$ |
| max–min (selector làm leader, giải bằng projected gradient ascent) so với min–max (SLSQP) | 0.6082127 so với 0.6082130; $\lVert\theta^\star(q^\star)-\bar\theta\rVert = 3\cdot10^{-3}$ |
| Cận $4G^2/(\mu^2t)$ với $\eta_t = 1/(\mu t)$ | đúng với mọi $t$ từ 2 đến 20 000 |
| Thực tế quan sát | $\lVert\theta_T-\bar\theta\rVert^2 = 5.9\cdot10^{-9}$; độ dốc log–log $-2.13$, nhanh hơn cận |
| Đối chứng với $\eta$ cố định | dừng ở mức sàn khoảng $10^{-7}$, cho thấy bước giảm dần là cần thiết |

### Phạm vi

- Kết quả chỉ áp dụng cho phần $\theta$, trong chế độ lồi mạnh, với bước giảm dần.
- Tập $T_{hard}$ không hội tụ: nó vẫn đổi ở 508 trong 1000 bước cuối. Lý do là tại nghiệm, các task sát ngưỡng có loss bằng nhau, và cân bằng cần trọng số phân số. Trong notebook, $q^\star$ đặt đúng 0.5 tổng khối lượng lên 10 task lật.
- Mạng nơ-ron không thỏa giả thiết lồi mạnh, nên các mệnh đề trên không áp dụng cho trường hợp đó.

---

## 3. Phương pháp luận: chọn task và chọn mẫu tính chính xác được, chi phí thấp

**Chọn task.** Theo Mệnh đề 1, phản ứng tốt nhất của leader trên $Q_\alpha$ là lấy $K$ task có loss lớn nhất. Việc này chỉ cần sắp xếp, tốn $O(M\log M)$, hoặc $O(M)$ nếu dùng `argpartition`. Không cần giải một bài toán tối ưu nào.

### Mệnh đề 6 — k-DPP kernel chéo: lấy mẫu và xác suất biên chính xác trong O(n·k)

Với $L = \mathrm{diag}(w)$, xác suất của một tập $S$ có $|S| = k$ là
$$P(S) = \frac{\prod_{i\in S} w_i}{e_k(w_1,\dots,w_n)},$$
trong đó $e_l$ là đa thức đối xứng sơ cấp bậc $l$. Ký hiệu $E_{l,m} = e_l(w_1,\dots,w_m)$.

1. **Bảng $E$** được lập theo truy hồi $E_{l,m} = E_{l,m-1} + w_m E_{l-1,m-1}$, tốn $O(nk)$.
2. **Lấy mẫu** bằng một lần quét ngược từ $m = n$ về 1. Nếu còn phải chọn $l$ phần tử, thì chọn phần tử $m$ với xác suất $w_m E_{l-1,m-1}/E_{l,m}$, và bỏ qua với xác suất $E_{l,m-1}/E_{l,m}$. Lần quét tốn $O(n)$.
3. **Xác suất biên** được tính bằng bảng tiền tố $E$ và bảng hậu tố tương ứng, tốn $O(nk)$:
   $$\pi_i = \frac{w_i\sum_{l=0}^{k-1} e_l(w_1,\dots,w_{i-1})\, e_{k-1-l}(w_{i+1},\dots,w_n)}{e_k(w)}.$$
4. **Importance sampling correction.** Vì $\pi_i$ được biết chính xác, ước lượng Horvitz–Thompson
   $$\hat T = \sum_{i\in S} c_i/\pi_i$$
   là không chệch cho $\sum_i c_i$.

*Chứng minh.*
- Ý 2: tích các xác suất chọn và bỏ dọc lần quét rút gọn dần, chỉ còn $\prod_{i\in S} w_i \,/\, E_{k,n}$, đúng bằng $P(S)$.
- Ý 3: $P(i\in S)$ bằng tổng của $P(S)$ trên các tập chứa $i$. Đặt $w_i$ ra ngoài, phần còn lại tách thành tích của các đa thức đối xứng trên tiền tố và hậu tố.
- Ý 4: $\mathbb{E}\,\mathbf{1}[i\in S] = \pi_i$, rồi dùng tính tuyến tính của kỳ vọng. $\blacksquare$

**So sánh chi phí.** k-DPP với kernel tổng quát cần phân rã trị riêng, tốn $O(n^3)$. Với kernel chéo, các trị riêng chính là $w_i$, nên chỉ tốn $O(nk)$. Với $k = 0.4n$, chi phí này là $O(n^2)$.

### Kiểm bằng code (notebook, mục 3)

| Phép kiểm | Kết quả |
|---|---|
| $\pi_i$ từ quy hoạch động so với vét cạn ($n=10$, $k=4$, 210 tập) | sai khác $5.6\cdot10^{-16}$; tổng $\sum_i\pi_i = 4$ |
| Tần suất của 20 000 lần lấy mẫu so với $P(S)$ vét cạn | sai khác lớn nhất $0.003$ |
| Horvitz–Thompson trên một task thử ($k = 0.4n$) | trung bình lệch $-0.08\%$, trong phạm vi nhiễu Monte Carlo |
| Độ lệch chuẩn so với lấy $k$ mẫu đều | 4.19 so với 8.83 trên task này |

**Thời gian chạy.** Cột k-DPP chéo gồm cả lấy mẫu lẫn tính $\pi$; cột đối chứng chỉ tính riêng bước phân rã trị riêng mà kernel tổng quát bắt buộc phải làm.

| $n$ | $k$ | k-DPP chéo (s) | Chỉ riêng `eigh` (s) |
|---|---|---|---|
| 250 | 100 | 0.0018 | 0.0039 |
| 500 | 200 | 0.0088 | 0.0144 |
| 1000 | 400 | 0.0187 | 0.0920 |
| 2000 | 800 | 0.0739 | 0.4902 |

Chọn 20 % task khó nhất trong 100 000 task mất 0.2 ms.

### Bằng chứng từ bản tái lập của nhóm

Theo bảng thời gian chạy trên Kaggle (trung vị), thêm hai mức chọn task và chọn mẫu *không* làm meta-training chậm hơn MALIBO:

| Benchmark | Remake (s) | MALIBO (s) |
|---|---|---|
| HPOBench | 135 | 166 |
| NAS-Bench-201 | 116 | 121 |
| HPO-B | 87 | 141 |

Với Forrester, cả lần chạy mất 289 giây so với 406 giây. Điều này phù hợp với việc ở mỗi bước, leader chỉ chọn 13–17 % số task.

### Phạm vi

- Chi phí thấp có được chính vì kernel là ma trận chéo. Cũng vì vậy, k-DPP này không có lực đẩy giữa các mẫu giống nhau.
- Importance sampling correction không chệch khi chia cho $\pi_i$ ở *các mẫu được chọn*, theo dạng Horvitz–Thompson ở trên.

---

## Chạy lại

Mở `strengths.ipynb` bằng Jupyter hoặc PyCharm, chọn interpreter `.venv` của dự án, rồi chạy toàn bộ notebook.

Notebook trên nhánh này đã được chạy sẵn, nên các kết quả hiển thị ngay khi xem trên GitHub.
