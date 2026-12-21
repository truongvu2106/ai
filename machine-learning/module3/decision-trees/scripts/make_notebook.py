"""Generate notebooks/decision_trees.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Decision Trees: Learning Rules from Data\n\n"
       "Notebook đi theo câu chuyện trong video. Cùng các khu dân cư California và cùng câu hỏi như các bài trước: "
       "**giá nhà trung vị có trên 200.000 $ không?** Logistic regression luôn vẽ một đường thẳng. "
       "Hôm nay model là một **cây câu hỏi có/không**, và ta tự viết thuật toán mọc cây (CART) bằng tensor PyTorch."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, THRESHOLD, FEATURES\n"
         "from src.data import load_split, binary_label\n"
         "from src.models import DecisionTree, best_split, split_scores, gini, entropy, misclassification, accuracy\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(x_fit, p_fit), (x_val, p_val) = d['fit'], d['val']\n"
         "xf, xv = x_fit[list(FEATURES)].to_numpy(), x_val[list(FEATURES)].to_numpy()\n"
         "yf, yv = binary_label(p_fit, THRESHOLD), binary_label(p_val, THRESHOLD)\n"
         "print(xf.shape, xv.shape, 'share of yes:', yf.mean().round(3))"),
    md("## 1. Impurity: một node lẫn lộn tới mức nào?\n\n"
       "Gini = 1 − Σ p_k², entropy = −Σ p_k log₂ p_k, misclassification = 1 − max p_k."),
    code("p = np.linspace(0, 1, 101)\n"
         "c = torch.tensor(np.column_stack([1 - p, p]))\n"
         "for name, h in (('Gini', gini), ('entropy / 2', lambda c: entropy(c) / 2), ('misclassification', misclassification)):\n"
         "    plt.plot(p, h(c), label=name)\n"
         "plt.xlabel('share of yes in the node'); plt.legend(); plt.show()\n"
         "print('root Gini:', round(float(gini(torch.tensor([float((yf == 0).sum()), float(yf.sum())]))), 3))"),
    md("## 2. Câu hỏi đầu tiên: dò mọi feature, mọi ngưỡng"),
    code("x = torch.tensor(xf.astype(np.float32), dtype=torch.float64)\n"
         "y1h = torch.nn.functional.one_hot(torch.tensor(yf), 2).to(torch.float64)\n"
         "s = best_split(x, y1h)\n"
         "print(f'best question: {FEATURES[s.feature]} <= {s.threshold:.2f}  (children Gini {s.impurity:.3f}, gain {s.gain:.3f})')\n"
         "g, thr, _ = split_scores(x, y1h)\n"
         "ok = torch.isfinite(g[:, 0])\n"
         "plt.plot(thr[ok, 0], g[ok, 0]); plt.xlabel('income threshold ($10k)'); plt.ylabel('weighted Gini of the children'); plt.show()"),
    md("## 3. Mọc cây, đọc luật"),
    code("tree = DecisionTree().fit(xf, yf, device=device)\n"
         "for rule in tree.rules(FEATURES, max_depth=2):\n"
         "    print(' AND '.join(rule['if']), '->', 'yes' if rule['predict'] else 'no', f\"({rule['p_yes']:.0%} yes, {rule['n']} districts)\")\n"
         "print('full tree:', tree.n_leaves(), 'leaves, depth', tree.get_depth())"),
    md("## 4. Mọc đến khi thuần: overfitting\n\nVì cây mọc greedy từ trên xuống, d tầng đầu của cây đầy đủ chính là cây `max_depth = d`."),
    code("depths = range(1, tree.get_depth() + 1)\n"
         "plt.plot(depths, [accuracy(tree.predict(xf, k), yf) for k in depths], label='train')\n"
         "plt.plot(depths, [accuracy(tree.predict(xv, k), yv) for k in depths], label='validation')\n"
         "plt.xlabel('max_depth'); plt.ylabel('accuracy'); plt.legend(); plt.show()"),
    md("## 5. Kiểm soát cây: min_samples_leaf"),
    code("for m in (1, 5, 10, 20, 50):\n"
         "    t = DecisionTree(min_samples_leaf=m).fit(xf, yf, device=device)\n"
         "    print(m, t.n_leaves(), 'leaves  validation', round(accuracy(t.predict(xv), yv), 4))"),
    md("## 6. Cây có ổn định không? Bỏ 5% dữ liệu rồi mọc lại"),
    code("rng = np.random.default_rng(0)\n"
         "for _ in range(3):\n"
         "    keep = rng.random(len(xf)) > 0.05\n"
         "    t = DecisionTree().fit(xf[keep], yf[keep], device=device)\n"
         "    print('root:', FEATURES[t.feature[0]], round(t.threshold[0], 2),\n"
         "          ' different answers vs the first tree:', f'{1 - accuracy(t.predict(xv), tree.predict(xv)):.1%}')"),
    md("## 7. Thử thách\n\n"
       "1. Bỏ `income` khỏi danh sách feature (chỉ còn house age, latitude, longitude). Câu hỏi đầu tiên của cây là gì? "
       "Validation accuracy tăng hay giảm so với cây bốn feature? Vì sao điều đó có thể xảy ra với một thuật toán greedy?\n"
       "2. Mọc lại với `criterion='entropy'` và `min_samples_leaf=10`. Bao nhiêu leaf thay đổi? Accuracy thay đổi bao nhiêu?\n\n"
       "Đoán trước, rồi chạy."),
    code("# your code here"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "decision_trees.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
