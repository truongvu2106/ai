# Linear Regression: Dự đoán giá nhà từ dữ liệu

PyTorch · chạy được trên CPU (train khoảng 1 giây)

Câu hỏi của bài: chỉ từ median income của một khu dân cư ở California, một đường thẳng
`y_hat = w * x + b` có thể dự đoán giá nhà tốt đến đâu? Và PyTorch tìm ra `w`, `b` bằng cách nào?

| Model (PyTorch) | Parameter | Test MAE | Test RMSE | R squared |
| --- | ---: | ---: | ---: | ---: |
| Baseline: luôn đoán giá trung bình | 0 | 90.501 $ | 113.945 $ | 0,00 |
| Linear Regression `nn.Linear(1, 1)` | 2 | 62.760 $ | 83.215 $ | 0,47 |

Model học được `w = 0,4198`, `b = 0,4457`: cứ thêm 10.000 $ median income thì giá nhà dự đoán
tăng khoảng 41.983 $. Kết quả khớp với nghiệm đóng của scikit-learn tới 5 chữ số.

Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, full-batch SGD, lr = 0,01,
3.000 step, CPU). Máy khác có thể lệch ở chữ số cuối.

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

Code tự dùng GPU nếu PyTorch thấy CUDA (in ra tên GPU), nếu không thì dùng CPU. Bài này đủ nhỏ để
CPU chạy rất nhanh, nên GPU là không bắt buộc.

## Quy trình

1. **Train và lưu số liệu** (lần đầu tự tải `housing.csv` khoảng 1,4 MB vào `data/`):
   ```powershell
   python -m src.train
   pytest
   ```
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/*.pt`.

2. **Notebook**: `jupyter notebook notebooks/linear_regression.ipynb`. Notebook đi theo đúng câu
   chuyện trong video: dữ liệu, tự vặn núm `w` và `b`, để PyTorch train, learning rate quá lớn,
   đọc kết quả, và những chỗ đường thẳng sai.

3. **Thử thách**: đổi learning rate thành `0.05`, rồi `0.08`. Đoán trước loss curve trông thế nào,
   rồi chạy để kiểm tra.

## Cấu trúc

```text
src/config.py     seed, learning rate, số step, đường dẫn, chọn CPU/GPU
src/data.py       tải CSV, chia train/test (seed 42), tensor [n, 1]
src/models.py     baseline_mean, linear, linear_no_bias (thử thách)
src/train.py      train_model, evaluate, predict, main() ghi outputs/
tests/            kiểm tra shape, số parameter và số liệu trong results.json
notebooks/        notebook cho người xem chạy theo
scripts/          make_notebook.py tạo lại notebook
```

## Dữ liệu và giới hạn

- Dữ liệu California Housing từ điều tra dân số Mỹ năm 1990: R. Kelley Pace và Ronald Barry (1997),
  "Sparse Spatial Autoregressions", *Statistics & Probability Letters*, qua kho StatLib. Bản CSV lấy
  từ [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- Mỗi dòng là một khu dân cư, không phải một căn nhà. Giá là median house value của khu.
- Giá trên 500.000 $ bị chặn trần ở 500.001 $ (965 khu), nên model sai nhiều nhất ở các khu đắt.
- Chỉ dùng một feature (median income). Đây là correlation, không phải causation.
