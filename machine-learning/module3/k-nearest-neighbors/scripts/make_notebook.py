"""Generate notebooks/k_nearest_neighbors.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# k-Nearest Neighbors (k-NN)\n\n"
       "Notebook đi theo câu chuyện trong video. Cùng các khu dân cư California và cùng câu hỏi như các bài trước: "
       "**giá nhà trung vị có trên 200.000 $ không?** Lần này không có weight, không có luật: "
       "model nhớ mọi khu đã thấy, rồi hỏi **k khu gần nhất**."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, THRESHOLD, FEATURES, K_GRID\n"
         "from src.data import load_split, binary_label\n"
         "from src.models import KNNClassifier, Standardizer, accuracy\n"
         "from src.train import sweep\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(x_fit, p_fit), (x_val, p_val) = d['fit'], d['val']\n"
         "xf, xv = (x[list(FEATURES)].to_numpy(copy=True) for x in (x_fit, x_val))\n"
         "yf, yv = binary_label(p_fit, THRESHOLD), binary_label(p_val, THRESHOLD)\n"
         "print(xf.shape, xv.shape, 'share of yes:', yf.mean().round(3))"),
    md("## 1. Ba dòng là đủ: cdist, topk, bỏ phiếu\n\nChỉ dùng latitude và longitude: hàng xóm theo đúng nghĩa đen."),
    code("sc = Standardizer().fit(xf[:, 2:])\n"
         "z_fit, z_val = sc.transform(xf[:, 2:]), sc.transform(xv[:, 2:])\n"
         "labels = torch.tensor(yf)\n"
         "dist = torch.cdist(z_val, z_fit, compute_mode='donot_use_mm_for_euclid_dist')   # every validation vs every stored district\n"
         "near = torch.topk(dist, k=3, largest=False).indices     # the 3 nearest\n"
         "p_yes = labels[near].double().mean(dim=1)               # share of yes votes\n"
         "print('three lines:   ', round(accuracy(p_yes > 0.5, yv), 4))\n"
         "# Many districts share the same coordinates, so distances can tie. KNNClassifier lets the one stored first win.\n"
         "print('KNNClassifier: ', round(accuracy(KNNClassifier(3).fit(z_fit, yf).predict(z_val), yv), 4))"),
    md("## 2. k là núm chỉnh độ phức tạp"),
    code("rows = sweep(z_fit, yf, z_val, yv, device, train=True)['rows']\n"
         "ks = [r['k'] for r in rows]\n"
         "plt.semilogx(ks, [r['train_acc'] for r in rows], 'o-', label='train')\n"
         "plt.semilogx(ks, [r['val_acc'] for r in rows], 'o-', label='validation')\n"
         "plt.xlabel('k'); plt.ylabel('accuracy'); plt.legend(); plt.show()"),
    md("## 3. Đơn vị đo quyết định ai là hàng xóm"),
    code("s4 = Standardizer().fit(xf)\n"
         "dollars = np.array([10_000., 1., 1., 1.])\n"
         "for name, a, b in (('income in $10k', xf, xv), ('income in $', xf * dollars, xv * dollars),\n"
         "                   ('standardized', s4.transform(xf), s4.transform(xv))):\n"
         "    print(f\"{name:15s} best validation accuracy {sweep(a, yf, b, yv, device)['best']['val_acc']:.4f}\")"),
    md("## 4. Thêm feature chưa chắc đã tốt\n\nKéo giãn hai cột vị trí rồi đo lại: đổi khoảng cách là đổi model."),
    code("for w in (0, 1, 3, 10):\n"
         "    s = torch.tensor([1., 1., w, w], dtype=torch.float64)\n"
         "    b = sweep(s4.transform(xf) * s, yf, s4.transform(xv) * s, yv, device)['best']\n"
         "    print(f\"location x {w:<3} k = {b['k']:<4} validation {b['val_acc']:.4f}\")"),
    md("## 5. Curse of dimensionality\n\nKhu gần nhất và khu xa nhất: ở nhiều chiều, tỉ số khoảng cách tiến dần tới 1."),
    code("for dim in (2, 8, 32, 128):\n"
         "    q, pts = torch.randn(200, dim), torch.randn(len(xf), dim)\n"
         "    dd = torch.cdist(q, pts)\n"
         "    print(f'{dim:4d} dimensions: nearest / farthest = {(dd.min(1).values / dd.max(1).values).mean():.2f}')"),
    md("## 6. Thử thách\n\n"
       "1. Bỏ `house_age`, giữ income, latitude và longitude (nhớ standardize). Validation accuracy sẽ gần với 82,9% của bốn feature, "
       "hay gần với 88,6% của bản đồ? Vì sao?\n"
       "2. Thử `KNNClassifier(k, p=1)` (Manhattan) và `weights='distance'` trên cùng dữ liệu đó.\n\n"
       "Đoán trước, rồi chạy."),
    code("# your code here"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "k_nearest_neighbors.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
