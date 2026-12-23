"""Generate notebooks/support_vector_machines.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Support Vector Machines and Decision Boundaries\n\n"
       "Notebook đi theo câu chuyện trong video. Cùng các khu dân cư California và cùng câu hỏi: **giá nhà trung vị có trên 200.000 $ không?** "
       "Lần này ta tìm **con đường rộng nhất** giữa hai lớp, rồi xem khu nào thật sự giữ con đường đó."),
    code("import sys, json, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, THRESHOLD, FEATURES, RESULTS_PATH\n"
         "from src.data import load_split, binary_label\n"
         "from src.models import KernelSVM, Standardizer, accuracy, linear_predict, perceptron_line, train_linear_svm, train_logistic\n"
         "set_seed()\n"
         "d = load_split()\n"
         "(x_fit, p_fit), (x_val, p_val) = d['fit'], d['val']\n"
         "xf, xv = (x[list(FEATURES)].to_numpy(copy=True) for x in (x_fit, x_val))\n"
         "yf, yv = binary_label(p_fit, THRESHOLD), binary_label(p_val, THRESHOLD)\n"
         "print(xf.shape, xv.shape, 'share of yes:', yf.mean().round(3))"),
    md("## 1. Con đường rộng nhất\n\nBa mươi khu trong video (rất rẻ hoặc rất đắt, chọn sao cho một đường thẳng tách được)."),
    code("s = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))['small']\n"
         "z, y = np.array(s['z']), np.array(s['label'])\n"
         "m = KernelSVM(C=1e5, kernel='linear', tol=1e-6).fit(z, y)\n"
         "print('w =', m.w.numpy().round(3), ' b =', round(m.b, 3), ' street width = 2/|w| =', round(m.street_width, 3))\n"
         "xs = np.linspace(-1.5, 2.5, 2)\n"
         "for k, style in ((-1, '--'), (0, '-'), (1, '--')):\n"
         "    plt.plot(xs, (k - m.b - float(m.w[0]) * xs) / float(m.w[1]), 'k' + style)\n"
         "plt.scatter(*z.T, c=np.where(y == 1, 'seagreen', 'crimson'))\n"
         "plt.scatter(*z[m.support].T, s=160, facecolors='none', edgecolors='orange', linewidths=2)\n"
         "plt.ylim(-2, 2); plt.xlabel('income (standardized)'); plt.ylabel('house age (standardized)'); plt.show()"),
    md("## 2. Bỏ hết, chỉ giữ support vectors"),
    code("only = KernelSVM(C=1e5, kernel='linear', tol=1e-6).fit(z[m.support], y[m.support])\n"
         "print('all 30 districts:', m.w.numpy().round(4), ' only', len(m.support), 'districts:', only.w.numpy().round(4))"),
    md("## 3. Hinge loss: linear SVM bằng gradient descent, cạnh logistic regression"),
    code("sc = Standardizer().fit(xf)\n"
         "zf, zv = sc.transform(xf), sc.transform(xv)\n"
         "svm, logi = train_linear_svm(zf, yf, C=1.0), train_logistic(zf, yf)\n"
         "print('linear SVM (hinge)  ', round(accuracy(linear_predict(svm, zv), yv), 4))\n"
         "print('logistic regression ', round(accuracy(linear_predict(logi, zv), yv), 4))"),
    md("## 4. Kernel: cong trên bản đồ\n\nMột phần tư số khu để chạy nhanh (vài giây). Thử đổi `gamma` và `C`."),
    code("sm = Standardizer().fit(xf[:, 2:])\n"
         "mf, mv = sm.transform(xf[:, 2:]), sm.transform(xv[:, 2:])\n"
         "n = len(mf) // 4\n"
         "for gamma in (1, 100, 1000, 100000):\n"
         "    k = KernelSVM(C=1.0, gamma=gamma).fit(mf[:n], yf[:n])\n"
         "    print(f'gamma = {gamma:<7} train {accuracy(k.predict(mf[:n]), yf[:n]):.3f}  validation {accuracy(k.predict(mv), yv):.3f}  '\n"
         "          f'support vectors {len(k.support):,} / {n:,}')"),
    md("## 5. Thử thách\n\n"
       "1. Với `gamma = 100000`, gần như khu nào cũng thành support vector. Vì sao validation lại tụt mạnh? (Gợi ý: K(a, b) còn bao nhiêu khi hai khu cách nhau 0,01?)\n"
       "2. Viết `poly_kernel(a, b) = (a @ b.T + 1) ** 3`, thêm vào `KernelSVM.K` (nhớ: `fit` cần đường chéo K(i, i)) "
       "và xem ranh giới trên bản đồ.\n\n"
       "Đoán trước, rồi chạy."),
    code("# your code here"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "support_vector_machines.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
