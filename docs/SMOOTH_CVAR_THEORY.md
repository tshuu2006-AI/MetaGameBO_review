# Smooth CVaR cho tối ưu Task-Level trong MetaGameBO

## 1. Phạm vi và tuyên bố nghiên cứu

Tài liệu này trình bày nền tảng toán học và cách tích hợp Smooth CVaR vào **Task-Level Leader** của MetaGameBO Remake. Softplus smoothing, CVaR và biểu diễn đối ngẫu đều là các ý tưởng toán học đã có; đóng góp ở đây chỉ là áp dụng chúng như một giả thuyết thực nghiệm cho MetaGameBO. Không tuyên bố phát minh Smooth CVaR, hội tụ toàn cục, tổng quát hóa tốt hơn, hay loss thấp hơn trước khi có bằng chứng thực nghiệm.

Mọi thành phần ngoài Leader được giữ nguyên: ResFFN, task embedding, LFBO labeling, utility sample weights, k-DPP Follower, cập nhật trọng số mẫu nhân, Adam với learning rate `0.001`, gradient clipping của controlled protocol, loss, chia dữ liệu theo observation, Laplace approximation, Thompson sampling, gradient boosting và target-task adaptation. J1/J2 không huấn luyện local model, không dùng excess loss, Z-score, ESS target, uniform mixing hoặc clipping của KL-DRO V2.1.

## 2. VaR, CVaR và biểu diễn Rockafellar–Uryasev

Với biến mất mát (L), (mathrm{VaR}_\alpha(L)) là một phân vị mức α: đó là ngưỡng mà xác suất loss không vượt ngưỡng đạt ít nhất α. VaR chỉ mô tả vị trí ngưỡng, không phản ánh độ lớn của các loss ở xa phía trên ngưỡng.

CVaR (còn gọi Expected Shortfall hoặc Average Value-at-Risk) đo trung bình phần đuôi loss xấu. Với phân phối có nguyên tử hoặc mẫu hữu hạn, cách nói “kỳ vọng có điều kiện (L\geq\mathrm{VaR})” có thể mơ hồ do khối lượng tại ngưỡng. Biểu diễn Rockafellar–Uryasev xử lý đúng trường hợp này:

\[
\operatorname{CVaR}_\alpha(L)
=\min_{\xi\in\mathbb R}\left\{
\xi+\frac{1}{1-\alpha}\mathbb E[(L-\xi)_+]
\right\}.
\]

Với (M) task đồng xác suất:

\[
F_0(\xi)=\xi+\frac{1}{M(1-\alpha)}
\sum_{i=1}^M(L_i-\xi)_+.
\]

Giá trị nhỏ nhất là empirical CVaR. KDE Gauss **không cần thiết** để tính giá trị này. KDE trong `CVaRTasks` cũ chỉ là heuristic ước lượng một ngưỡng liên tục rồi chọn mọi task thỏa (L_i\geq\xi_{KDE}); số task được chọn và tổng khối lượng đuôi vì thế không nhất thiết bằng (M(1-α)).

Đặt (k=M(1-α)). Nếu (k=q+r), (q=\lfloor k\rfloor), (0\le r<1), empirical CVaR là tổng (q) loss lớn nhất cộng (r) lần loss kế tiếp, rồi chia cho (k). Khi loss tại biên bị hòa, một nghiệm đối ngẫu tự nhiên và bất biến theo hoán vị là chia đều khối lượng còn lại cho tất cả task hòa tại biên. Nghiệm này không chọn tùy tiện theo chỉ số. Với tất cả loss bằng nhau, mọi trọng số bằng (1/M).

Khi (M) nhỏ, (k) có thể nhỏ hơn 1. Công thức phân số vẫn hợp lệ: với một task, trọng số của task đó là 1; với hai hoặc ba task, không cần ép “ít nhất một task” bằng một quy tắc làm tròn riêng. Tuy nhiên CVaR thực nghiệm khi đó có phương sai cao và chỉ đại diện cho rất ít task.

## 3. Biểu diễn đối ngẫu của empirical CVaR

Đặt β = (1-α). Với các task đồng xác suất:

\[
\operatorname{CVaR}_\alpha(L)=
\max_{p\in\mathcal P_\alpha}\sum_i p_iL_i,
\qquad
\mathcal P_\alpha=\left\{p:\;p_i\ge0,\ \sum_i p_i=1,\ p_i\le\frac1{M\beta}\right\}.
\]

“Simplex” Σpᵢ=1 biến (p) thành một phân phối xác suất trên task. Cận (p_i\le 1/(Mβ)) ngăn một task duy nhất chiếm khối lượng tùy ý, đồng thời vẫn cho phép dồn toàn bộ khối lượng lên phần đuôi xấu nhất. Với (M=200,α=0.8), cận là (1/40=0.025). Đây là ràng buộc cấu trúc mà softmax KL-DRO không bị chặn không có.

Nếu 40 loss lớn nhất phân biệt tại biên, mỗi task nhận 0.025 và các task khác nhận 0. Nếu có hòa tại biên, có nhiều nghiệm tối ưu; cách chia đều trên nhóm hòa là nhất quán nhưng không phải nghiệm duy nhất.

## 4. Smooth CVaR bằng Softplus

Thay (x_+=\max(x,0)) bởi

\[
\phi_\tau(x)=\tau\log(1+e^{x/\tau}),\qquad\tau>0,
\]

ta có

\[
F_\tau(\xi;L)=\xi+\frac1{M\beta}
\sum_i\phi_\tau(L_i-\xi),
\qquad
\operatorname{SCVaR}_{\alpha,\tau}(L)=\min_\xi F_\tau(\xi;L).
\]

Đạo hàm theo ngưỡng là

\[
F'_\tau(\xi)=1-\frac1{M\beta}
\sum_i\sigma\!\left(\frac{L_i-\xi}{\tau}\right).
\]

Do đó nghiệm ξ* thỏa

\[
\sum_i\sigma\!\left(\frac{L_i-\xi^*}{\tau}\right)=M\beta,
\]

và gradient theo loss (theo định lý envelope) là

\[
p_i=\frac{\sigma((L_i-\xi^*)/\tau)}{M\beta}.
\]

Mỗi (p_i>0), tổng bằng 1 nhờ phương trình ngưỡng, (p_i<1/(Mβ)), và (p_i) không giảm theo (L_i). Khi loss hòa, trọng số bằng nhau. Khi τ giảm, đường sigmoid tiến tới bước nhảy nhưng tại đúng điểm hòa giới hạn không bắt buộc trùng một quy tắc hard-selection tùy ý.

## 5. Tính lồi, tồn tại và duy nhất

Softplus là hàm lồi trơn. Vì (L_i-ξ) là affine theo ξ, (F_τ) lồi. Cụ thể,

\[
F''_\tau(\xi)=\frac1{M\beta\tau}
\sum_i\sigma_i(1-\sigma_i)>0
\]

cho mọi ξ hữu hạn, τ>0 và loss hữu hạn. Vì vậy hàm lồi nghiêm ngặt.

Khi ξ → +∞, (F_τ(ξ)\simξ→+∞). Khi ξ → −∞, Softplus tiến tới (L_i-ξ), nên hệ số của ξ là (1-1/β=-α/β<0); nhân với ξ → −∞ cho (+∞). Do tính coercive và liên tục, nghiệm tồn tại; do lồi nghiêm ngặt, nghiệm duy nhất.

Hàm

\[
g(\xi)=\sum_i\sigma((L_i-\xi)/\tau)-M\beta
\]

liên tục và giảm nghiêm ngặt từ (M-Mβ=Mα>0) xuống −(Mβ<0). Vì vậy bisection có một nghiệm duy nhất.

## 6. Chuẩn hóa, cận trọng số và ESS

Điều kiện bậc nhất cho Σpᵢ=1. Sigmoid nằm trong (0,1), nên (0<p_i<1/(Mβ)). Từ (p_i\le c=1/(Mβ)) và Σpᵢ=1:

\[
\sum_i p_i^2\le c\sum_i p_i=c,
\quad\Rightarrow\quad
\mathrm{ESS}=\frac1{\sum_i p_i^2}\ge M\beta.
\]

Cận ESS là hệ quả của risk envelope, không phải heuristic ESS adaptation.

## 7. Hội tụ và sai số xấp xỉ

Với mọi (x):

\[
0\le\phi_\tau(x)-x_+\le\tau\log2.
\]

Do đó với mọi ξ:

\[
0\le F_\tau(\xi)-F_0(\xi)
\le\frac{\tau\log2}{\beta}.
\]

Lấy minimum hai vế (và đánh giá mỗi hàm tại nghiệm của hàm kia) cho:

\[
0\le \operatorname{SCVaR}_{\alpha,\tau}(L)
-\operatorname{CVaR}_\alpha(L)
\le\frac{\tau\log2}{1-\alpha}.
\]

Vì cận trên tiến về 0, Smooth CVaR hội tụ đều theo giá trị tới empirical CVaR khi τ → 0. Điều này không đồng nghĩa quỹ đạo tối ưu neural network hoặc performance held-out phải hội tụ đơn điệu.

## 8. Đối ngẫu entropy nhị phân — không phải ordinary KL-DRO

Đồng nhất thức Fenchel của Softplus là

\[
\tau\log(1+e^{x/\tau})
=\max_{0\le q\le1}\{qx+\tau H_b(q)\},
\]

với (H_b(q)=-q\log q-(1-q)\log(1-q)). Thay vào primal và tối thiểu theo ξ buộc Σqᵢ=(Mβ). Đặt (p_i=q_i/(Mβ)), ta được biểu diễn chính xác:

\[
\operatorname{SCVaR}_{\alpha,\tau}(L)
=\max_{p\in\mathcal P_\alpha}
\left\{
\sum_i p_iL_i
+\frac{\tau}{M\beta}\sum_i H_b(M\beta p_i)
\right\}.
\]

Vì vậy Smooth CVaR là CVaR risk envelope có regularizer **binary entropy separable**. Nó vẫn giữ simplex và hard cap. Đây không phải entropy Shannon của chính phân phối (p), cũng không phải KL ball quanh uniform như ordinary KL-DRO. Sigmoid là nghiệm bậc nhất của bài toán capacity-constrained này; softmax là nghiệm điển hình của Shannon/KL regularization không có cùng hard cap.

## 9. Cách triển khai số

`smooth_cvar_weights`:

1. detach raw task losses, xác thực shape, finite, α và τ;
2. đặt bracket từ min/max loss cộng một biên theo τ và logit của α;
3. chạy số vòng bisection bị chặn trên cùng device, không đồng bộ CPU ở từng vòng;
4. dùng `torch.sigmoid` và `torch.nn.functional.softplus`, không tự tính `exp`;
5. kiểm tra residual, tổng trọng số, tính không âm và cap;
6. ghi ξ, residual, số vòng, ESS, entropy, min/max weight, top-tail mass và Smooth-CVaR value.

J1 dùng raw loss, fractional tail mass và chia đều tie boundary. J2 dùng raw loss và mọi trọng số dương; không cắt các trọng số nhỏ để tăng tốc. Do đó Follower có thể xử lý nhiều task hơn CVaR-KDE hard selection; overhead phải được đo bằng runtime thực tế.

## 10. Gradient toán học và thuật toán Leader–Follower

Nếu cùng một vector (L(\theta)) được dùng trong cả objective và gradient update, ∇ theo loss của minimized Smooth CVaR là (p), và gradient theo θ là Σpᵢ∇Lᵢ theo định lý envelope.

Triển khai MetaGameBO controlled lại là một thuật toán luân phiên: Leader tính trọng số từ held-out task losses khi có, trong khi gradient neural network được tạo từ training samples do k-DPP Follower chọn; Follower còn cập nhật sample weights nhân sau mỗi bước. Vì vậy toàn bộ thuật toán **không được mô tả như exact gradient descent trên một Smooth-CVaR objective duy nhất**. Smooth-CVaR chỉ xác định chính sách task weighting của Leader.

## 11. Giới hạn nghiên cứu

- Trơn hơn không bảo đảm loss dự đoán thấp hơn hoặc tổng quát hóa tốt hơn.
- Phân phối task weight rộng hơn vẫn có thể gây gradient interference.
- τ nhỏ gần hard CVaR; τ lớn tăng regularization và có thể làm yếu tail focus.
- Forrester đơn lẻ không chứng minh ưu thế tổng quát.
- Held-out weighted BCE/CVaR không chứng minh BO regret tốt hơn trên unseen target tasks.
- Dùng cùng evaluation seeds để phát triển nhiều τ làm kết quả mang tính exploratory; không được chọn τ trên 10 seed cuối rồi gọi đó là đánh giá không chệch.
- Baseline chỉ được paired khi seed, dataset, observation split, initialization, budget, shared configuration và metric definition tương thích. Khác source digest chỉ do thêm selector mới không tự động làm baseline vô hiệu; digest của shared components mới là bằng chứng liên quan.

## 12. Tài liệu nền tảng

- R. T. Rockafellar và S. Uryasev, [Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf), *Journal of Risk*, 2000.
- R. T. Rockafellar và S. Uryasev, *Conditional Value-at-Risk for General Loss Distributions*, *Journal of Banking & Finance*, 2002 (được liệt kê tại [trang công bố của Uryasev](https://uryasev.github.io/publications/)).
- [MOSEK Modeling Cookbook, mục Softplus và relative entropy](https://docs.mosek.com/MOSEKModelingCookbook-letter.pdf): tính lồi và mô hình hóa Softplus/log-sum-exp.

