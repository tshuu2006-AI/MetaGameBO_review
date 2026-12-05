# Chạy benchmark Smooth CVaR trên Kaggle

1. Import `kaggle_forrester_smooth_cvar.ipynb` vào Kaggle.
2. Tải `metagamebo_smooth_cvar_code.zip` lên dưới dạng dataset, rồi gắn dataset bằng **Add Input**. Notebook tự tìm ZIP hoặc mã nguồn đã được Kaggle giải nén.
3. Bật **Settings → Accelerator → GPU** và chọn **Save Version → Save & Run All**.
4. Khi chạy xong, tải `forrester_smooth_cvar_results.zip` từ **Output**. ZIP chứa bảng kết quả theo seed, bảng tổng hợp, biểu đồ và checkpoint.

Notebook chạy J2-main trên Forrester với 10 seed và bỏ qua phần đối chiếu baseline. Tạo lại ZIP mã nguồn bằng `python scripts/package_smooth_cvar.py` nếu có thay đổi code.

```bash
python -m experiments.forrester_smooth_cvar \
  --seeds 10 \
  --alpha 0.8 \
  --tau 0.025 \
  --iterations 2000 \
  --protocol controlled \
  --selector smooth \
  --no-baseline \
  --output /kaggle/working/results/forrester_smooth_cvar \
  --resume \
  --hours 11 \
  --device cuda
```

Kiểm tra CLI và cấu hình mà không train:

```bash
python -m experiments.forrester_smooth_cvar --dry-run --no-baseline
```

Nếu cần ghép cặp về sau, thay `--no-baseline` bằng `--baseline <đường-dẫn>` để đọc lại các kết quả CVaR-KDE đã lưu.
