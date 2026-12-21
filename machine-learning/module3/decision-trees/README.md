# Decision Trees: Learning Rules from Data

PyTorch · chạy được trên CPU (cả bài khoảng 20 giây)

Cùng các khu dân cư California và cùng câu hỏi như các bài trước: **"giá nhà trung vị có trên 200.000 $ không?"**.
Logistic regression luôn vẽ ranh giới bằng một đường thẳng. Bài này đổi hẳn cách học: model là một **cây câu hỏi có/không**,
mỗi câu hỏi chỉ nhìn một feature so với một ngưỡng. Ta **tự viết thuật toán mọc cây (CART) bằng tensor PyTorch**
(`torch.sort` + `torch.cumsum` để thử mọi ngưỡng cùng lúc) và đối chiếu với scikit-learn.

Feature: `income` (10.000 $), `house_age` (năm), `latitude`, `longitude`.

| Thử nghiệm (validation, 3.302 khu) | Kết quả |
| --- | --- |
| Luôn đoán "không" | accuracy 56,7% |
| Câu hỏi đầu tiên (dò 10.811 ngưỡng) | income ≤ 4,12: Gini 0,487 → 0,362; trái 23,3% "có", phải 75,5% |
| Accuracy không thấy một split có ích | trong nhánh income ≤ 4,12: split 2,91 giữ nguyên số khu đoán sai (gain 0), Gini 0,357 → 0,331 |
| Mọc cây bằng accuracy vs Gini (10 tầng) | 78,2% vs 85,2% (entropy 84,8%) |
| Chỉ dùng vị trí (latitude, longitude) | logistic (một đường thẳng) 69,6%; cây 2/4/6/12 tầng: 65,4% / 73,0% / 77,5% / 85,3% |
| Income + house age (ranh giới gần đường chéo) | logistic 77,5%; cây 6 tầng 77,6% |
| Cây mọc tới khi thuần | 24 tầng, 1.553 leaf (602 leaf chỉ một khu); train 100%, validation 84,6% |
| Kiểm soát cây | max_depth tốt nhất 13: 85,6%; min_samples_leaf = 10: 534 leaf, 86,2%; pruning (`ccp_alpha`): 271 leaf, 86,4% |
| Xác suất của cây đầy đủ | mọi khu nhận p = 0 hoặc 1, sai 15,4%; log loss 5,33 (logistic 0,40) |
| Bỏ ngẫu nhiên 5% khu rồi mọc lại (5 lần) | cây mới trả lời khác cây gốc ở 8,3%–14,3% khu; một lần root đổi 4,12 → 4,57 |
| Test set, mở một lần (4.128 khu) | cây (min_samples_leaf = 10): **87,4%**; logistic cùng 4 feature: 81,7%; luôn "không": 58,1%. Log loss: cây 1,18, logistic 0,40 |

Cây của bài giống hệt cây của scikit-learn tới 6 tầng; cây đầy đủ trùng 97,6% câu trả lời
(khác nhau ở các ngưỡng hoà nhau trong node rất nhỏ). Số liệu trên lấy từ một lần chạy `python -m src.train` (seed 42, CPU).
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
   Tạo `outputs/results.json`, `outputs/history.npz` và `outputs/models/tree.pt` (các node của cây cuối cùng).

2. **Notebook**: `jupyter notebook notebooks/decision_trees.ipynb` (tạo lại bằng `python scripts/make_notebook.py`).

3. **Thử thách**: bỏ `income` khỏi danh sách feature. Câu hỏi đầu tiên của cây là gì? Validation accuracy tăng hay giảm?
   Vì sao điều đó có thể xảy ra với một thuật toán greedy? Rồi thử `criterion="entropy"` với `min_samples_leaf=10`.

## Ý chính trong code

```python
xs, order = torch.sort(x, dim=0)                 # mỗi feature sắp xếp một lần
left = torch.cumsum(y1h[order], dim=0)[:-1]       # số khu mỗi lớp bên trái của MỌI ngưỡng, cùng lúc
right = y1h.sum(0) - left
g = (n_left * gini(left) + n_right * gini(right)) / n   # Gini của hai nhóm, trung bình theo số khu
# chọn ngưỡng có g nhỏ nhất (trung điểm giữa hai giá trị liên tiếp), chia node, lặp lại trong từng nhóm con
tree = DecisionTree(min_samples_leaf=10).fit(x_fit, y_fit)
tree.predict(x_val)           # lớp đa số của leaf
tree.predict_proba(x_val)     # tỉ lệ "có" trong leaf: xác suất theo bậc
```
Ngoài đời: `sklearn.tree.DecisionTreeClassifier(criterion="gini", max_depth=..., min_samples_leaf=..., ccp_alpha=...)`.

## Cấu trúc

```
src/config.py   seed, câu hỏi (ngưỡng 200k), bốn feature, các giá trị max_depth / min_samples_leaf thử, get_device()
src/data.py     tải CSV, features, nhãn, chia fit/validation/test như các bài trước
src/models.py   gini, entropy, misclassification, split_scores, best_split, DecisionTree (fit, predict, predict_proba, rules),
                logistic regression của bài trước để so sánh
src/train.py    mọi thử nghiệm → outputs/results.json
tests/          kiểm tra impurity, tìm split, cây khớp scikit-learn, và các con số
```

## Dữ liệu và giới hạn

California Housing (điều tra dân số Mỹ 1990; Pace & Barry, 1997), bản CSV của Géron (handson-ml2). Giá bị chặn trần ở 500.001 $.
Cây tìm bằng greedy (tìm cây tối ưu là NP-complete), không ngoại suy được ngoài vùng dữ liệu, bất ổn khi dữ liệu đổi,
và cho xác suất thô. Pruning ở đây dùng `ccp_alpha` của scikit-learn. Random Forests và các ensemble để dành cho bài sau.
