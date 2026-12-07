# Project: House Price Prediction

PyTorch · chạy được trên CPU (cả project khoảng 10 giây)

Project khép lại phần Regression. Không có thuật toán mới: ta ghép mọi thứ đã học thành **một quy trình
end-to-end** trên California Housing, và kết thúc bằng **một file** chứa cả tiền xử lý lẫn model.

1. Nhìn dữ liệu → 2. Khoá test set → 3. Baseline → 4. Mỗi lần một thay đổi, validation quyết định →
5. Mở test set một lần → 6. Phân tích lỗi → 7. Lưu cả pipeline

## Kết quả

Bậc thang trên validation set (3.302 khu), mỗi nấc thêm một thay đổi:

| Nấc | Thay đổi | Cột | Validation MAE | Validation RMSE | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Đoán luôn giá trung bình (baseline) | 0 | 91.953 $ | 117.141 $ | 0,000 |
| 1 | 8 feature số, standardize | 8 | 54.032 $ | 75.132 $ | 0,588 |
| 2 | + one-hot `ocean_proximity` | 12 | 53.348 $ | 74.702 $ | 0,593 |
| 3 | + log của 4 cột đuôi dài | 12 | 48.798 $ | 68.819 $ | 0,655 |
| 4 | + clip z vào [−5, 5] | 12 | 48.214 $ | 67.115 $ | 0,672 |
| 5 | + đa thức bậc 2 | 48 | 42.212 $ | 59.939 $ | 0,738 |
| 6 | + đa thức bậc 3 (được chọn) | 168 | 40.720 $ | 58.253 $ | 0,753 |
| – | đa thức bậc 3 nhưng **không clip** | 168 | 43.316 $ | 112.517 $ | 0,077 |

Test set (4.128 khu), mở **một lần**, sau khi fit lại trên toàn bộ 16.512 khu train:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Đoán luôn giá trung bình | 90.501 $ | 113.945 $ | 0,000 |
| 8 feature số | 52.931 $ | 73.095 $ | 0,588 |
| Pipeline cuối | 40.303 $ | 58.705 $ | 0,735 |

Phân tích lỗi (test): 59,4% khu trong ±20% giá thật; khu dưới 100.000 $ bị đoán cao trung bình 23.675 $,
khu 300.000–500.000 $ bị đoán thấp 49.438 $, 172 khu bị chặn trần ở 500.001 $ bị đoán thấp 63.820 $.

Pipeline lưu trong `outputs/models/house_price_pipeline.pt` (khoảng 4,7 KB); load lại cho dự đoán giống hệt (lệch 0 $).
Cùng pipeline dựng bằng scikit-learn cho dự đoán lệch tối đa 3,7·10⁻⁸ $.

Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, float64, CPU). Máy khác có thể lệch ở chữ số cuối.

## Cài đặt (Windows, PowerShell)

```powershell
cd <thư mục project>
python -m venv .venv
.venv\Scripts\Activate.ps1

# Chọn MỘT trong hai lệnh cài PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cpu      # chỉ CPU
pip install torch --index-url https://download.pytorch.org/whl/cu126    # GPU NVIDIA (CUDA)

pip install -r requirements.txt
```

Code tự dùng GPU nếu PyTorch thấy CUDA (chỉ cho phần kiểm tra bằng gradient descent), nếu không thì dùng CPU.
Project đủ nhỏ để CPU chạy rất nhanh.

## Quy trình

1. **Chạy toàn bộ project** (lần đầu tự tải `housing.csv` khoảng 1,4 MB vào `data/`):
   ```powershell
   python -m src.train
   pytest
   ```
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/house_price_pipeline.pt`.

2. **Dùng pipeline đã lưu cho một khu mới** (như một ứng dụng thật):
   ```powershell
   python -m src.predict
   ```

3. **Notebook**: `jupyter notebook notebooks/house_price_prediction.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`).

4. **Thử thách**: train trên log của giá rồi đổi ngược về đô; bỏ các khu bị chặn trần khỏi tập fit; thử clip ±3 và ±8.

## Ý chính trong code

```python
from src.pipeline import HousePricePipeline
pipe = HousePricePipeline(log=True, clip=5.0, degree=3, onehot=True).fit(table_train, y_train)
pipe.predict(table_test)                      # bảng thô vào, giá bằng đô ra
pipe.save("outputs/models/house_price_pipeline.pt")
HousePricePipeline.load("outputs/models/house_price_pipeline.pt")   # torch.load(..., weights_only=True)
```

Thứ tự các bước trong pipeline (mọi thống kê đều học từ bảng train): lấp ô trống bằng median → log của
`rooms`, `bedrooms`, `population`, `occupancy` → standardize → clip ±5 → đa thức → one-hot (bỏ cột đầu) → `nn.Linear`.

## Cấu trúc

```text
src/config.py     seed, cách chia dữ liệu, bậc thang các thay đổi, chọn CPU/GPU
src/data.py       tải CSV, bảng thô (8 cột số + 1 cột chữ), chia fit / validation / test (giống các bài trước)
src/metrics.py    MAE, RMSE, R²
src/pipeline.py   HousePricePipeline: fit, transform, predict, save, load
src/train.py      toàn bộ project, main() ghi outputs/
src/predict.py    load pipeline và dự đoán cho một khu mới
tests/            pipeline (số cột, lấp ô trống, clip, save/load) và số liệu trong results.json
notebooks/        notebook cho người xem chạy theo
scripts/          make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- California Housing, điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV lấy từ
  [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- Giá trên 500.000 $ bị ghi thành 500.001 $ (965 khu): model không thể học phần giá trên mức đó, và sai số đo được
  ở các khu này còn thấp hơn sai số thật. Tuổi nhà dừng ở 52 năm.
- Dữ liệu năm 1990, theo khu (block group) chứ không theo từng căn nhà: không dùng để định giá nhà hôm nay.
- Model là linear regression trên feature đa thức: kéo dự đoán về phía giữa (khu rẻ bị đoán cao, khu đắt bị đoán thấp),
  có thể dự đoán vượt 500.000 $ hoặc âm ở khu bất thường.
- Một lần chia validation duy nhất; cross-validation sẽ cho ước lượng ổn định hơn.

## Nguồn

- Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*, chương 2 "End-to-End Machine Learning Project".
- Zhang et al., *Dive into Deep Learning*, "Predicting House Prices on Kaggle" và "Model Selection, Underfitting, and Overfitting" (d2l.ai).
- scikit-learn: "Common pitfalls and recommended practices" (data leakage, Pipeline), `DummyRegressor`, regression metrics.
- Kuhn & Johnson, *Feature Engineering and Selection*, §6.1 (biến đổi feature lệch).
- PyTorch Tutorials: "Saving and Loading Models"; tài liệu `torch.load` (`weights_only`).
