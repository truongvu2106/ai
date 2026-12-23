# k-Nearest Neighbors (k-NN)

PyTorch · chạy được trên CPU (cả bài dưới một phút)

Cùng các khu dân cư California và cùng câu hỏi như các bài trước: **"giá nhà trung vị có trên 200.000 $ không?"**.
Bài trước, decision tree học các câu hỏi. Bài này model **không học gì khi train**: nó nhớ mọi khu, rồi với một khu mới,
tìm **k khu gần nhất** và cho bỏ phiếu. Ta tự viết bằng `torch.cdist` + `torch.topk` và đối chiếu với scikit-learn.

Feature: `income` (10.000 $), `house_age` (năm), `latitude`, `longitude`.

| Thử nghiệm (validation, 3.302 khu) | Kết quả |
| --- | --- |
| Chỉ dùng vị trí | logistic 69,6%; cây 12 tầng (bài trước) 85,3%; **k-NN, k = 3: 88,6%** |
| k trên bản đồ (train / validation) | k = 1: 96,4% / 87,5%; k = 101: 84,8% / 83,5%; k = 3.001: 70,1% / 69,2% |
| Đơn vị đo (bốn feature, k tốt nhất) | để nguyên 81,3%; income bằng đô 75,6%; standardized 82,9% |
| Bốn feature so với hai | thêm income và house age: 88,6% → 82,9%; kéo giãn vị trí 10 lần: 87,3% |
| Thêm 64 cột nhiễu | k-NN 82,9% → 67,9%; logistic vẫn khoảng 81% |
| Log loss (bốn feature) | k = 1: 6,43; k = 21: 0,51; k = 201: 0,40 (logistic 0,40) |
| Biến thể | Manhattan 83,7% (k = 9); trọng số 1/khoảng cách 83,2% (k = 31) |
| Giấu mọi khu fit trong bán kính 20 km | 89,1% → 67,0% (1.000 khu validation) |
| Test set, mở một lần (4.128 khu) | k-NN vị trí, k = 3: **88,1%**; cây 87,4%; k-NN bốn feature 83,0%; logistic 81,7%; luôn "không" 58,1% |

k-NN của bài cho câu trả lời giống scikit-learn ở 100% khu validation (bốn feature, k = 21). Số liệu lấy từ một lần chạy
`python -m src.train` (seed 42, CPU). Nhiều khu có cùng khoảng cách (toạ độ làm tròn 0,01 độ); code của bài cho khu được lưu trước thắng khi hoà.
Thư viện khác phá hoà theo cách khác, nên có thể lệch vài phần nghìn.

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
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/knn.pt` ("model" chính là tập train đã standardize).

2. **Notebook**: `jupyter notebook notebooks/k_nearest_neighbors.ipynb` (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: bỏ `house_age`, giữ income, latitude và longitude. Validation accuracy sẽ gần 82,9% (bốn feature) hay gần 88,6% (bản đồ)? Vì sao?

## Ý chính trong code

```python
dist = torch.cdist(part, self.x, p=self.p, ...)       # khoảng cách từ mỗi khu mới tới MỌI khu đã nhớ
_, idx = torch.topk(dist + first, k, largest=False)   # k khoảng cách nhỏ nhất
votes = self.y[idx].double(); votes.mean(dim=1)       # tỉ lệ phiếu "có" = xác suất

knn = KNNClassifier(k=3).fit(z_fit, y_fit)            # chỉ lưu dữ liệu
knn.predict(z_val)
```
Ngoài đời: `sklearn.neighbors.KNeighborsClassifier(n_neighbors=..., weights=..., p=...)`, đặt sau `StandardScaler` trong một pipeline.

## Cấu trúc

```
src/config.py   seed, câu hỏi (ngưỡng 200k), bốn feature, các giá trị k thử, get_device()
src/data.py     tải CSV, features, nhãn, chia fit/validation/test như các bài trước
src/models.py   Standardizer, KNNClassifier (neighbors, predict_proba, predict), vote_shares, logistic regression để so sánh
src/train.py    mọi thử nghiệm → outputs/results.json
tests/          kiểm tra láng giềng, bỏ phiếu, đơn vị đo, khớp scikit-learn, và các con số
```

## Dữ liệu và giới hạn

California Housing (điều tra dân số Mỹ 1990; Pace & Barry, 1997), bản CSV của Géron (handson-ml2). Giá bị chặn trần ở 500.001 $.
k-NN trên bản đồ chỉ tốt khi có khu đã biết ở gần: ở một vùng hoàn toàn mới, accuracy giảm mạnh. Kết quả decision tree được trích
từ bài Decision Trees (cùng cách chia dữ liệu), không chạy lại ở đây.
