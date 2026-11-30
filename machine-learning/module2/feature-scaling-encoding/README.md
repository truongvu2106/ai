# Feature Scaling, Encoding, and Preprocessing

PyTorch · chạy được trên CPU (cả bài khoảng 20 giây)

Câu hỏi của bài: cùng một model linear regression, cùng một learning rate, vì sao lần này loss nổ tung?
Ta đi từ **bảng thô** của California Housing (ô trống, thang đo lệch nhau, một cột chữ) tới một tensor
mà model học được: lấp ô trống, scale cột số, mã hoá cột chữ, và học mọi thống kê từ training set.

| Thử nghiệm (test set 4.128 khu) | Kết quả |
| --- | --- |
| Gradient descent, lr = 0,1, feature raw | loss lên vô cực sau 28 bước |
| Condition number của Hessian: raw / min-max / standardized | 5,5·10¹⁰ / 8,2·10⁴ / 42,8 |
| 1.000 bước GD, mỗi cách ở lr ổn định tốt nhất | raw còn cao hơn loss tốt nhất 154%, min-max 3,5%; standardized chạm đáy sau 195 bước |
| Nghiệm đóng trên raw, min-max, standardized | cùng RMSE 73.095 $ (dự đoán lệch tối đa 6,4·10⁻⁸ $) |
| Cột `ocean_proximity` bỏ đi / mã số A–Z / mã số thứ tự khác / one-hot | RMSE 73.095 $ / 73.050 $ / 72.556 $ / 71.894 $ |
| One-hot đủ 5 cột + bias | 14 cột nhưng rank 13 (dummy variable trap); bỏ một cột: rank 13/13 |
| Công thức đầy đủ (12 feature, 13 tham số), GD lr = 0,1 | RMSE 71.954 $, R² 0,601 |
| Bộ tiền xử lý PyTorch so với scikit-learn `ColumnTransformer` | lệch tối đa 1,7·10⁻¹³ |

Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, full-batch gradient descent, float64, CPU).
Máy khác có thể lệch ở chữ số cuối.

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

1. **Chạy thử nghiệm và lưu số liệu** (lần đầu tự tải `housing.csv` khoảng 1,4 MB vào `data/`):
   ```powershell
   python -m src.train
   pytest
   ```
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/final.pt`
   (model cùng median, mean, std và danh sách category của training set).

2. **Notebook**: `jupyter notebook notebooks/feature_scaling_encoding.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: fit scaler trên toàn bộ dữ liệu rồi giải least squares, RMSE test có đổi không và vì sao?
   Chạy GD trên feature raw với lr lớn hơn 2/λ_max một chút. Clip `occupancy` trước min-max.

## Dùng bộ tiền xử lý

```python
from src.preprocess import Preprocessor
prep = Preprocessor(scale="standard", encode="onehot_drop").fit(table_train)   # học từ train
x_train = prep.transform(table_train)
x_test = prep.transform(table_test)                                            # dùng lại thống kê của train
```

## Cấu trúc

```text
src/config.py      seed, learning rate, số step, chọn CPU/GPU
src/data.py        tải CSV, bảng thô (8 cột số, cột chữ ocean), chia train/test (seed 42, giống các bài trước)
src/preprocess.py  Preprocessor: lấp ô trống bằng median, standard / min-max, ordinal / one-hot
src/models.py      LinearRegression, least_squares (lstsq), Hessian của MSE
src/train.py       tất cả thử nghiệm, main() ghi outputs/
tests/             Preprocessor, dummy trap, scale không đổi nghiệm, số liệu trong results.json
notebooks/         notebook cho người xem chạy theo
scripts/           make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- California Housing, điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV (có thêm cột
  `ocean_proximity`) lấy từ [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- `ISLAND` chỉ có 4 khu trong training set: weight của nó (+142.712 $) không đáng tin.
- Với linear regression không regularization, scaling không đổi nghiệm. Với ridge, k-NN, SVM hay mạng neural thì có.
- Giá trên 500.000 $ bị chặn trần ở 500.001 $.

## Nguồn

- Goodfellow, Bengio, Courville, *Deep Learning*, §4.3.1 và §8.2.1: condition number và gradient descent.
- LeCun, Bottou, Orr, Müller (1998), "Efficient BackProp", *Neural Networks: Tricks of the Trade*, LNCS 1524.
- Zhang et al., *Dive into Deep Learning*, §5.7 (d2l.ai): standardization, điền thiếu, one-hot.
- scikit-learn User Guide, "Common pitfalls and recommended practices"; docs của `StandardScaler`, `MinMaxScaler`,
  `OneHotEncoder`, `SimpleImputer`, `ColumnTransformer`.
- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, §3.2 và §3.4.
- Géron, *Hands-On Machine Learning*, ch. 2.
