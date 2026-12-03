# Polynomial Regression and Nonlinear Relationships

PyTorch · chạy được trên CPU (cả bài khoảng 20 giây)

Câu hỏi của bài: giá nhà ở California thay đổi theo vĩ độ thế nào? Một đường thẳng nói "gần như không đổi"
(R² 0,02). Nhưng giá có hai đỉnh, ở Los Angeles và vùng vịnh San Francisco. Ta uốn model **tuyến tính**
bằng các feature mới x, x², x³…, scale trước khi luỹ thừa, và để **validation set** chọn bậc.

| Thử nghiệm | Kết quả |
| --- | --- |
| Giá theo vĩ độ, đường thẳng (bậc 1) | validation R² 0,019; test RMSE 112.621 $ |
| Bậc do validation chọn (thử 0 tới 10) | bậc 10: validation R² 0,152; test RMSE 105.083 $; đỉnh ở vĩ độ 34,1° và 37,5° |
| Luỹ thừa của vĩ độ raw vs standardized | corr(x, x²) 0,9997 vs 0,49; condition bậc 2: 2,0·10¹¹ vs 10,4; bậc 3 raw: suy biến với float64 |
| Gradient descent trên luỹ thừa đã standardize | bậc 2: 20 bước, bậc 3: 87, bậc 4: 689, bậc 5: 7.702, bậc 6: chưa tới sau 20.000 |
| 20 khu, bậc 2 vs bậc 12 | RMSE trên 20 khu 128.205 $ vs 80.569 $; validation 115.540 $ vs 1,3 tỉ $; bậc 12 thua ở 200/200 mẫu ngẫu nhiên |
| Bậc tốt nhất theo cỡ dữ liệu (trung vị) | 20 khu: 1; 200 khu: 6; 2.000 khu trở lên: 10 |
| Tám feature, bậc 1 / 2 / 3 / 4 | 9 / 45 / 165 / 495 cột; RMSE fit 71.843 / 64.715 / 58.305 / 52.802 $; validation RMSE 75.132 $ / 398.916 $ / 25,4 triệu $ / 84 tỉ $ |
| Thủ phạm ở bậc 2 | một khu có 1.243 người/hộ (z = 233, gấp đôi giá trị lớn nhất khi fit): dự đoán −22,4 triệu $ |
| So với scikit-learn (`StandardScaler` + `PolynomialFeatures` + `LinearRegression`) | lệch tối đa 4,4·10⁻⁶ $ |

Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, float64, CPU). Máy khác có thể lệch ở chữ số cuối.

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
   Tạo `outputs/results.json`, `outputs/history.npz`, `outputs/models/latitude_degree_10.pt`
   (model cùng mean và std của vĩ độ) và `outputs/models/gd_degree_3.pt` (bậc 3, train bằng gradient descent).

2. **Notebook**: `jupyter notebook notebooks/polynomial_regression.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: trên 20 khu, bậc nào thắng trên validation? Clip feature đã standardize vào [−5, 5]
   trước khi luỹ thừa, validation RMSE của bậc 2 đổi thế nào? Thay latitude bằng income.

## Ý chính trong code

```python
from src.features import Standardizer, poly_features
scaler = Standardizer().fit(lat_fit)                 # scale TRƯỚC khi luỹ thừa
x_poly = poly_features(scaler.transform(lat_fit), 3) # [z, z², z³]
model = build_model(3)                               # vẫn là nn.Linear(3, 1): tuyến tính theo weight
```

## Cấu trúc

```text
src/config.py    seed, split, các bậc thử, chọn CPU/GPU
src/data.py      tải CSV, 8 feature, chia fit / validation / test (test giống các bài trước)
src/features.py  Standardizer, poly_features (một feature), poly_features_multi (nhiều feature, thứ tự như scikit-learn)
src/models.py    LinearRegression (nn.Linear), least_squares (lstsq), Hessian của MSE
src/train.py     tất cả thử nghiệm, main() ghi outputs/
tests/           feature đa thức, số cột, số liệu trong results.json
notebooks/       notebook cho người xem chạy theo
scripts/         make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- California Housing, điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV lấy từ
  [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- Chỉ một feature (vĩ độ) nên R² thấp: bài này về hình dạng của quan hệ, không phải model tốt nhất.
- Ta dừng ở bậc 10: từ bậc 12, kể cả sau khi standardize, các cột luỹ thừa gần song song tới mức hai bộ giải
  (PyTorch và scikit-learn) cho kết quả khác nhau. Bậc cao hơn nên dùng spline hoặc đa thức trực giao.
- Đa thức không đáng tin bên ngoài vùng dữ liệu đã fit (extrapolation).
- Giá trên 500.000 $ bị chặn trần ở 500.001 $.

## Nguồn

- Bishop, *Pattern Recognition and Machine Learning* (2006), §1.1 và §3.1: polynomial curve fitting, model tuyến tính theo tham số.
- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, §5.1 (basis expansions), §7.2–7.3 (bias–variance, chọn model).
- Zhang et al., *Dive into Deep Learning*, "Model Selection, Underfitting, and Overfitting" (d2l.ai).
- scikit-learn docs: `PolynomialFeatures`, ví dụ "Underfitting vs. Overfitting".
- Gautschi (1990), "How (un)stable are Vandermonde systems?": luỹ thừa trên nút thực luôn ill-conditioned, tăng theo hàm mũ; Runge (1901): dao động ở biên.
