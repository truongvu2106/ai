# Support Vector Machines and Decision Boundaries

PyTorch · chạy trên CPU (toàn bộ thử nghiệm khoảng 6 phút với 4 nhân)

Cùng các khu dân cư California và cùng câu hỏi như các bài trước: **"giá nhà trung vị có trên 200.000 $ không?"**.
k-NN giữ lại mọi khu. SVM làm ngược lại: tìm **con đường rộng nhất** giữa hai lớp, và chỉ những khu chạm lề đường, các **support vector**, quyết định ranh giới.

| Thử nghiệm | Kết quả |
| --- | --- |
| 30 khu tách được bằng một đường thẳng | đường rộng 0,81; chỉ 3 support vector; bỏ 27 khu còn lại: không đổi |
| Rộng hơn có tốt hơn? (206 mẫu ngẫu nhiên) | SVM 90,8%; một đường tách trung bình 90,6%; đường tệ nhất trong 60 đường 87,4% |
| C trên 100 khu bình thường | C = 0,1: rộng 1,61; C = 1: 1,04; C = 100: 0,68 |
| Bốn feature, đường thẳng (validation) | linear SVM 81,4%; logistic regression 81,0% |
| Bản đồ, đường thẳng | linear SVM 69,6%; logistic regression 69,6% |
| Bản đồ, kernel RBF, C = 10 | γ = 1: 71,5%; 100: 84,4%; 1.000: 87,3%; 10.000: 86,6% |
| Bản đồ, tốt nhất (C = 100, γ = 1.000) | **87,7%**, giữ 4.246 / 13.210 khu (k-NN: 88,6%, giữ tất cả) |
| Test set, mở một lần (4.128 khu) | SVM vị trí **88,3%**; k-NN 88,1%; cây 87,4%; SVM bốn feature 84,4%; logistic 81,7%; linear SVM 81,5%; luôn "không" 58,1% |

SVM và k-NN trên test chỉ hơn kém nhau 10 khu: coi như hoà. SVM của bài cho câu trả lời giống scikit-learn ở 99,94% khu validation
(cả hai đều dừng ở sai số 0,001). Số liệu lấy từ một lần chạy `python -m src.train` (seed 42, CPU).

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

Bài này luôn chạy trên CPU, kể cả khi máy có GPU: SMO gồm rất nhiều bước nhỏ nối tiếp nhau, GPU không giúp được.

## Quy trình

1. **Chạy thử nghiệm và lưu số liệu** (lần đầu tự tải `housing.csv` khoảng 1,4 MB vào `data/`):
   ```powershell
   python -m src.train
   pytest
   ```
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/svm.pt`. Máy ít nhân hơn thì giảm `WORKERS` trong `src/config.py`.

2. **Notebook** (dưới một phút): `jupyter notebook notebooks/support_vector_machines.ipynb` (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: đẩy `gamma` lên 100.000. Bao nhiêu khu thành support vector? Vì sao validation tụt mạnh?

## Ý chính trong code

```python
torch.clamp(1 - t * score, min=0)                                # hinge loss: 0 khi đã qua khỏi lề
loss = hinge_loss(score, t).mean() + 0.5 * w.square().sum() / (C * n)   # linear SVM = logistic regression với loss khác

torch.exp(-gamma * dist ** 2)                                    # kernel RBF
self.K(z, self.sv) @ self.coef + self.b                          # dự đoán: chỉ cần support vector
```
Ngoài đời: `make_pipeline(StandardScaler(), SVC(C=..., gamma=...))`; dữ liệu rất lớn thì `LinearSVC` hoặc `SGDClassifier(loss="hinge")`.

## Cấu trúc

```
src/config.py   seed, câu hỏi (ngưỡng 200k), các giá trị C và gamma thử, WORKERS
src/data.py     tải CSV, features, nhãn, chia fit/validation/test như các bài trước
src/models.py   hinge_loss, train_linear_svm (primal), KernelSVM (dual, SMO), kernel, perceptron và logistic để so sánh
src/train.py    mọi thử nghiệm → outputs/results.json
tests/          hinge loss, margin tính tay, điều kiện của dual, kernel trick, khớp scikit-learn, và các con số
```

## Dữ liệu và giới hạn

California Housing (điều tra dân số Mỹ 1990; Pace & Barry, 1997), bản CSV của Géron (handson-ml2). Giá bị chặn trần ở 500.001 $.
Ba mươi khu trong ví dụ đầu được chọn cho dễ nhìn (rất rẻ hoặc rất đắt, tách được bằng một đường thẳng). C = 100 nằm ở mép lưới đã thử.
Score của SVM không phải xác suất. Kết quả k-NN và decision tree trích từ hai bài đó (cùng cách chia dữ liệu).
