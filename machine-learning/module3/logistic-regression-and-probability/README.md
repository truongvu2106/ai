# Logistic Regression and Probability

PyTorch · chạy được trên CPU (cả bài khoảng 15 giây)

Cùng các khu dân cư California và cùng câu hỏi như bài Classification: Predicting Categories:
**"giá nhà trung vị có trên 200.000 $ không?"**. Bài trước dùng `nn.Linear` + MSE trên nhãn 0/1 và thấy ba vết nứt.
Bài này giữ `nn.Linear`, thêm **sigmoid** để score thành **xác suất**, đổi loss thành **cross-entropy** (maximum likelihood),
rồi kiểm tra xem xác suất đó có đáng tin không.

| Thử nghiệm (validation, 3.302 khu) | Kết quả |
| --- | --- |
| Baseline: luôn đoán "không" / luôn đoán p = 0,42 | accuracy 56,7%; log loss 0,685 |
| Logistic, một feature: z = 1,014·income − 4,190, p = σ(z) | ranh giới income 4,13 (MSE: 4,42; ngưỡng tốt nhất dò tay: 4,12); accuracy 75,7%; log loss 0,500 |
| Odds | mỗi 10.000 $ thu nhập nhân odds với e^1,014 = 2,76; p(4) = 0,47 → p(5) = 0,71, nhưng p(8) = 0,981 → p(9) = 0,993 |
| Cross-entropy vs MSE trên sigmoid, cùng điểm xuất phát sai (w = −4) | gradient tại z = −5: 0,993 vs 0,013; vượt 70% accuracy sau 20 bước vs 154 bước |
| Vết nứt 1: xác suất trong (0, 1) | p validation từ 0,025 đến 0,99998 (MSE: 128 khu > 1, 18 khu < 0) |
| Vết nứt 2: 436 khu "đúng quá" | chiếm 0,05% cross-entropy (3,3% MSE); bỏ đi: ranh giới 4,13 → 4,13 (MSE: 4,42 → 4,20) |
| Calibration (10 nhóm) | lệch trung bình 2,1 điểm %; nhóm 0,9–1,0: dự đoán 96,2%, thực tế 96,3% |
| Câu hỏi hiếm > 400.000 $ (income + house age) | ngưỡng 0,5: bắt 118/302, báo nhầm 26; ngưỡng 0,2: bắt 187, báo nhầm 147 |
| Vết nứt 3: softmax cho bốn dải giá | dự đoán 331 / 2.005 / 433 / 533 (MSE: 0 / 2.620 / 0 / 682); accuracy 52,8% (MSE 48,0%) |
| Test set, mở một lần (4.128 khu, income + house age) | accuracy 77,3%, log loss 0,476 (baseline 58,1%, 0,680); model MSE bài trước: 78,1% |

Vòng lặp gradient descent khớp scikit-learn (không regularization) tới khoảng 10⁻⁷.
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
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/` (`logistic_income.pt`, `logistic_income_age.pt`,
   `softmax_bands.pt`: weight cùng mean và std của feature).

2. **Notebook**: `jupyter notebook notebooks/logistic_regression_and_probability.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: ở câu hỏi > 400.000 $, thay vì hạ ngưỡng, đặt `pos_weight = 3` trong `nn.BCEWithLogitsLoss`.
   Bắt được bao nhiêu khu đắt, báo nhầm bao nhiêu, so với ngưỡng 0,2? Vẽ lại reliability diagram: xác suất còn thật thà không?

## Ý chính trong code

```python
model = nn.Linear(n_features, 1)               # vẫn là score tuyến tính: z = w·x + b (logit)
loss_fn = nn.BCEWithLogitsLoss()               # sigmoid + cross-entropy trong một bước, ổn định số học
loss = loss_fn(model(z), y)                    # KHÔNG tự gọi sigmoid trước (sẽ thành sigmoid hai lần)
p = torch.sigmoid(model(z_val))                # chỉ gọi sigmoid khi cần đọc xác suất
pred = (p > cut)                               # quyết định là một lựa chọn riêng, theo chi phí lỗi
# nhiều lớp: nn.Linear(n_features, K) + nn.CrossEntropyLoss() (softmax nằm sẵn bên trong)
```

## Cấu trúc

```
src/config.py   seed, câu hỏi (ngưỡng 200k, 400k, bốn dải giá), bước học, get_device()
src/data.py     tải CSV, features (income, house_age), nhãn, chia fit/validation/test như các bài trước
src/models.py   Standardizer, train_logistic, train_sigmoid_mse (để so sánh), train_softmax, predict_proba,
                log_loss, calibration, confusion
src/train.py    mọi thử nghiệm → outputs/results.json
tests/          kiểm tra building block (sigmoid, softmax, gradient (p − y)·x, log loss) và các con số
```

## Dữ liệu và giới hạn

California Housing (điều tra dân số Mỹ 1990; Pace & Barry, 1997), bản CSV của Géron (handson-ml2). Giá bị chặn trần ở 500.001 $.
Logistic regression vẫn là model tuyến tính: ranh giới là đường thẳng (siêu phẳng). Khi dữ liệu tách được hoàn toàn,
weight phình mãi; khi đó cần regularization (scikit-learn mặc định có L2). Hệ số cho thấy liên hệ, không phải nhân quả.
Precision, recall, ROC để dành cho phần Model Evaluation.
