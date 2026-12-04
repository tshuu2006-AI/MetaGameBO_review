Điểm mạnh của MetaGameBO

① Tối ưu phần đuôi thay vì trung bình (formulation and objective)
- Meta-learning cho Bayesian optimization trước đây (MALIBO, ABLR, FSBO) cực tiểu loss trung bình, nên nhóm task hiếm bị lấn át. MetaGameBO cực tiểu CVaR của loss giữa các task.
- Chứng minh (Mệnh đề 1): CVaR là cận trên cho loss trung bình của mọi nhóm chiếm ít nhất (1 − α) số task meta-training, không cần biết trước nhóm đó là gì.
- Bản tái lập (Forrester, 5 seed): bật riêng CVaR giảm loss held-out so với MALIBO 10–29 %.
- Notebook mục 1 (26 setting × 50 seed; 4 họ tổng hợp, các biến thể α, M, tỉ lệ thiểu số, và 16 search space HPO-B): CVaR test giảm có ý nghĩa ở 24/26 setting.
  - Setting gốc: loss nhóm khó trên task test mới giảm 27 %, tốt hơn ở 50/50 seed; đổi lại loss trung bình tăng 16 %.
  - HPO-B: giảm 0.5–13 % ở 14/16 search space; 7607 và 7609 không có ý nghĩa.
  - Đối chứng không có task thiểu số: CVaR làm tệ hơn, đúng dự đoán.
- Phạm vi: bằng chứng là về loss phân loại, chưa phải regret của Bayesian optimization; hiệu quả cần task nguồn không đồng nhất.

② Trò chơi mức task nhất quán với CVaR (soundness of the claims)
- Trong chế độ lồi mạnh mà bài giả thiết:
  - Cân bằng của trò chơi task selector – meta-learner chính là nghiệm CVaR (Mệnh đề 3, Sion's minimax theorem).
  - Phần mức task của Algorithm 1 là projected subgradient descent trên CVaR (Mệnh đề 4, Danskin's theorem).
  - Phần θ của Định lý 1 đúng, với tốc độ O(1/t), chặt hơn O(log t / t) mà bài báo phát biểu (Mệnh đề 5).
- Notebook mục 2 (10 setting × 20 seed; 4 họ tổng hợp, α và μ khác nhau, 2 search space HPO-B): mỗi phát biểu của bài (Eq. 2, Eq. 5, Algorithm 1, Theorem 1) được kiểm riêng; cân bằng của Eq. 5 trùng nghiệm CVaR với sai khác ≤ 8·10⁻⁶; cận hội tụ đúng ở 200/200 lần chạy.
- Phạm vi: cần top-K chính xác và bước học giảm dần; phần T_hard của Định lý 1 không hội tụ.

③ Bền hơn khi task mục tiêu lệch phân phối (generality)
- Bài nêu "distribution shift vulnerability" là hạn chế của các phương pháp trước. Một dạng shift thực tế: lúc dùng gặp nhiều task khó hơn lúc meta-train.
- Lập luận (hệ quả của Mệnh đề 1): mô hình trung bình tốt trên task điển hình nhưng kém trên task khó, nên loss tăng nhanh khi target có nhiều task khó. Mô hình CVaR huấn luyện trên nhóm task tệ nhất, nên loss gần như không đổi.
- Notebook mục 3 (26 setting × 50 seed, dùng lại mô hình của mục 1): đường loss của CVaR phẳng hơn ở mọi setting; giữ có ý nghĩa ở 24/26.
  - Setting gốc: khi target chuyển từ toàn task điển hình sang toàn task khó, loss CVaR tăng 0.02, loss ERM tăng 0.36.
  - CVaR thắng khi tỉ lệ task khó ở target vượt khoảng 40 % (lúc train là 20 %). Trên HPO-B, ngưỡng này là 26–79 %.
- Phạm vi: dưới ngưỡng đó, tức khi target giống hoặc dễ hơn lúc train, ERM vẫn tốt hơn. Shift ở đây chỉ là đổi tỉ lệ các loại task đã thấy.
