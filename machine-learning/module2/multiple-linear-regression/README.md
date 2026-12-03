# Multiple Linear Regression: Học từ nhiều feature

PyTorch · chạy được trên CPU (train chưa tới 1 giây)

Câu hỏi của bài: hai khu dân cư ở California có cùng median income nhưng giá nhà chênh nhau gấp đôi.
Đường thẳng một feature đoán cùng một giá cho cả hai. Nếu cho model nhìn tám feature cùng lúc,
`y_hat = w1*x1 + ... + w8*x8 + b`, nó dự đoán tốt hơn đến đâu? Và đọc các weight thế nào cho đúng?

| Model (PyTorch, test set 4.128 khu) | Parameter | Test MAE | R squared |
| --- | ---: | ---: | ---: |
| Baseline: luôn đoán giá trung bình | 0 | 90.501 $ | 0,00 |
| Một feature (income) | 2 | 62.760 $ | 0,467 |
| Income + latitude + longitude | 4 | 54.188 $ | 0,583 |
| Tám feature `nn.Linear(8, 1)` | 9 | 52.931 $ | 0,588 |

Weight đọc theo đơn vị thật (các feature khác giữ nguyên): +10.000 $ income → +44.723 $;
lên bắc 1 độ latitude → −41.522 $. Số phòng mỗi hộ: xét một mình +7.748 $ mỗi phòng, trong model
tám feature −12.223 $ (đổi dấu, vì "giữ các feature khác cố định" là một câu hỏi khác).
Kết quả khớp nghiệm đóng (scikit-learn `LinearRegression`) tới 4 chữ số.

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

2. **Notebook**: `jupyter notebook notebooks/multiple_linear_regression.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`). Notebook đi theo câu chuyện trong video:
   bảng tám feature, loss nổ khi không standardize, train, đọc weight, so với model một feature.

3. **Thử thách**: bỏ standardize và tìm learning rate lớn nhất mà loss không nổ; thêm
   `ocean_proximity` bằng one-hot encoding; bỏ `population` rồi xem test error.

## Cấu trúc

```text
src/config.py     seed, learning rate, số step, đường dẫn, chọn CPU/GPU
src/data.py       tải CSV, tám feature, chia train/test (seed 42, giống bài Linear Regression)
src/models.py     MeanBaseline; LinearRegression (nn.Linear + mean/std của training set làm buffer)
src/train.py      train_model, evaluate, closed_form, main() ghi outputs/
tests/            shape, số parameter, scaler, khớp nghiệm đóng, số liệu trong results.json
notebooks/        notebook cho người xem chạy theo
scripts/          make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- California Housing, điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV lấy
  từ [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- Tám feature theo `fetch_california_housing` của scikit-learn, tính từ các cột tổng trong CSV
  (rooms, bedrooms, occupancy là trên mỗi hộ). 207 khu thiếu số phòng ngủ: điền median của training set.
- mean và std để standardize chỉ tính trên training set (tránh data leakage).
- Giá trên 500.000 $ bị chặn trần ở 500.001 $; model sai nhiều nhất ở các khu này.
- Model vẫn tuyến tính: mỗi feature đóng góp theo một đường thẳng, không có tương tác. Đây là
  correlation, không phải causation.
