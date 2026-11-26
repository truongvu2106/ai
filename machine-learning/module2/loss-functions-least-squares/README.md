# Loss Functions and Least Squares

PyTorch · chạy được trên CPU (cả bài chưa tới 15 giây)

Câu hỏi của bài: vì sao gần như ai cũng train regression bằng bình phương sai số, và nghiệm đóng của
least squares từ đâu ra? Ta train cùng một model với ba loss (MSE, MAE, Huber), cho 1% giá nhà bị
"gõ thừa một số 0", rồi giải least squares bằng normal equations và so với gradient descent.

| Model một feature (income), test set sạch 4.128 khu | Test MAE | Test RMSE |
| --- | ---: | ---: |
| Train bằng MSE, dữ liệu sạch | 62.760 $ | 83.215 $ |
| Train bằng MAE, dữ liệu sạch | 60.864 $ | 84.763 $ |
| Train bằng Huber (δ = 100.000 $), dữ liệu sạch | 61.405 $ | 83.617 $ |
| Train bằng MSE, 1% nhãn bị ×10 | 68.416 $ | 86.209 $ |
| Train bằng MAE, 1% nhãn bị ×10 | 60.893 $ | 84.604 $ |
| Train bằng Huber, 1% nhãn bị ×10 | 61.537 $ | 83.531 $ |

- Không feature nào (đoán một hằng số): MSE nhỏ nhất ở mean (207.016 $), MAE nhỏ nhất ở median (179.800 $).
- Tám feature, least squares: `torch.linalg.solve` cho đúng các weight mà gradient descent tìm ra sau
  1.000 step (lệch lớn nhất 3,4·10⁻⁵). Residual vuông góc với mọi cột: max |Aᵀr / n| ≈ 8,6·10⁻¹².
- Thêm một cột trùng lặp (rooms × 2): AᵀA suy biến (rank 9/10), condition number 5,5·10¹⁰ → 3,2·10²¹.

Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, full-batch SGD trên feature đã
standardize, lr = 0,1, 1.000 step, CPU). Máy khác có thể lệch ở chữ số cuối.

## Cài đặt (Windows, PowerShell)

```powershell
cd <thư mục bài học>
python -m venv .venv
.venv\Scripts\Activate.ps1

# Chọn MỘT trong hai lệnh cài PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cpu      # chỉ CPU
pip install torch --index-url https://download.pytorch.org/whl/cu126    # GPU NVIDIA (CUDA)

pip install -r requirements.txt
```

Code tự dùng GPU nếu PyTorch thấy CUDA, nếu không thì dùng CPU. Bài này đủ nhỏ để CPU chạy rất nhanh.

## Quy trình

1. **Train và lưu số liệu** (lần đầu tự tải `housing.csv` khoảng 1,4 MB vào `data/`):
   ```powershell
   python -m src.train
   pytest
   ```
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/*.pt`.

2. **Notebook**: `jupyter notebook notebooks/loss_functions_least_squares.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`). Notebook đi theo câu chuyện trong video:
   mean và median, ba loss trên dữ liệu có lỗi gõ, nghiệm đóng và residual vuông góc.

3. **Thử thách**: đổi `HUBER_DELTA` (0,25 và 2); tăng `TYPO_FRACTION` lên 5%; thêm một cột trùng lặp
   rồi gọi `least_squares`, sau đó thử `torch.linalg.lstsq`.

## Cấu trúc

```text
src/config.py     seed, learning rate, số step, delta của Huber, tỉ lệ lỗi gõ, chọn CPU/GPU
src/data.py       tải CSV, tám feature, chia train/test (seed 42, giống hai bài trước)
src/models.py     make_loss (MSE, MAE, Huber), LinearRegression (scaler là buffer), least_squares
src/train.py      train_model, evaluate, add_typos, main() ghi outputs/
tests/            công thức loss, mean/median, khớp nghiệm đóng, số liệu trong results.json
notebooks/        notebook cho người xem chạy theo
scripts/          make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- California Housing, điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV lấy
  từ [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- Lỗi gõ là giả lập: 165 khu (1% training set, chọn ngẫu nhiên seed 42) bị nhân giá với 10. Test set giữ nguyên.
- Giá trên 500.000 $ bị chặn trần ở 500.001 $. Residual của least squares lệch phải, nên giả định
  nhiễu Gaussian chỉ gần đúng.

## Nguồn

- Zhang et al., *Dive into Deep Learning*, §3.1 (d2l.ai): nghiệm giải tích, MSE và nhiễu Gaussian.
- Ng & Ma, *CS229 Lecture Notes*: normal equations, diễn giải xác suất của least squares.
- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, §2.4 và §3.2.
- Huber (1964), "Robust Estimation of a Location Parameter", *Annals of Mathematical Statistics* 35(1).
- PyTorch docs: `nn.MSELoss`, `nn.L1Loss`, `nn.HuberLoss`, `torch.linalg.solve`, `torch.linalg.lstsq`.
