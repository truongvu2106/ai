# Classification: Predicting Categories

PyTorch · chạy được trên CPU (cả bài khoảng 15 giây)

Câu hỏi của bài: cùng các khu dân cư California của phần Regression, nhưng thay vì "giá bao nhiêu?", ta hỏi
**"giá nhà trung vị có trên 200.000 $ không?"**. Ta dùng đúng model đã biết (`nn.Linear` + MSE, vòng lặp 4 bước) trên nhãn 0/1,
thêm một **quy tắc quyết định**, rồi tìm ba chỗ nó gãy. Ba chỗ gãy đó là lý do của bài sau: Logistic Regression and Probability.

| Thử nghiệm (validation, 3.302 khu) | Kết quả |
| --- | --- |
| Baseline: luôn đoán "không" | accuracy 56,7% |
| Một feature (income): s = 0,142·income − 0,126, "có" khi s > 0,5 | ngưỡng income 4,42; accuracy 74,7%; TP 813, FN 617, FP 218, TN 1.654 |
| Hai feature (income, house age) | decision boundary là đường thẳng; accuracy 77,2% |
| Câu hỏi hiếm: > 400.000 $ (9,1% khu "có") | luôn "không" 90,9%; model 92,5% nhưng chỉ bắt được 58/302 khu |
| Vết nứt 1: score không phải xác suất | s(income 15) = 2,00; 128 khu s > 1, 18 khu s < 0 |
| Vết nứt 2: bị phạt vì đúng quá | bỏ 436 khu đã đúng với s > 1: ngưỡng 4,42 → 4,20, accuracy 74,7% → 75,3% |
| Vết nứt 3: masking (4 dải giá, one-hot, argmax) | thật 573 / 1.296 / 811 / 622; dự đoán 0 / 2.620 / 0 / 682 |
| Xem trước bài sau: logistic regression (scikit-learn) | dự đoán 331 / 2.005 / 433 / 533; accuracy 52,8% |
| Accuracy là cầu thang (20 khu, kéo b qua 601 giá trị) | chỉ 11 mức accuracy; 96,7% bước không đổi |
| Test set, mở một lần (4.128 khu, model hai feature) | 78,1% so với baseline 58,1% |

Vòng lặp gradient descent khớp nghiệm least squares tới 1,7·10⁻¹⁶.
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
   Tạo `outputs/results.json`, `outputs/history.npz`, `outputs/models/income_only.pt` và `outputs/models/income_age.pt`
   (weight cùng mean và std của feature).

2. **Notebook**: `jupyter notebook notebooks/classification_predicting_categories.ipynb`
   (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: regression trên giá rồi so với 200.000 $: accuracy so với classifier thế nào? Ở câu hỏi > 400.000 $,
   đổi ngưỡng 0,5 thành 0,3: bắt được thêm bao nhiêu khu đắt, báo nhầm thêm bao nhiêu?

## Ý chính trong code

```python
y = binary_label(price, 200_000)                          # nhãn: 0 hoặc 1, là tên chứ không phải số
model = train_scores(z, torch.tensor(y), device, 1000, 0.1)   # nn.Linear + MSE, vòng lặp 4 bước như Linear Regression
pred = predict_binary(scores(model, z_val))               # quy tắc quyết định: "có" khi score > 0,5
accuracy(pred, y_val), confusion(pred, y_val)             # luôn so với majority_class(y)
# nhiều lớp: target one-hot, một score mỗi lớp, predict_class = argmax
```

## Cấu trúc

```
src/config.py   seed, câu hỏi (ngưỡng 200k, 400k, bốn dải giá), vòng lặp, get_device()
src/data.py     tải CSV, features (income, house_age), nhãn, chia fit/validation/test như các bài trước
src/models.py   Standardizer, train_scores (vòng lặp), least_squares (kiểm chứng), quy tắc quyết định, metric, baseline
src/train.py    mọi thử nghiệm → outputs/results.json
tests/          kiểm tra building block và các con số
```

## Dữ liệu và giới hạn

California Housing (điều tra dân số Mỹ 1990; Pace & Barry, 1997), bản CSV của Géron (handson-ml2). Giá bị chặn trần ở 500.001 $.
Nhãn ở đây được **tạo ra** từ giá để minh hoạ; khi đã có giá, regression rồi so ngưỡng cũng là một lựa chọn hợp lý (thử thách 1).
Classifier của bài là regression trên nhãn 0/1, cố ý dùng để thấy giới hạn; precision, recall, F1, ROC để dành cho phần Model Evaluation.
