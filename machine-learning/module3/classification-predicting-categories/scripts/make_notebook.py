"""Generate notebooks/classification_predicting_categories.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Classification: Predicting Categories\n\n"
       "Notebook đi theo câu chuyện trong video. Cùng các khu dân cư California như phần Regression, nhưng câu hỏi đổi từ "
       "\"bao nhiêu?\" sang \"loại nào?\": **giá nhà trung vị có trên 200.000 $ không?**\n\n"
       "Ta chỉ dùng thứ đã biết: `nn.Linear` + MSE + vòng lặp 4 bước, train trên nhãn 0/1, rồi thêm một quy tắc quyết định. "
       "Sau đó ta tìm ba vết nứt của cách làm này, và vì sao không train thẳng accuracy được."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, THRESHOLD, RARE_THRESHOLD, GD_STEPS, GD_LR\n"
         "from src.data import load_split, binary_label, band_label\n"
         "from src.models import (Standardizer, train_scores, scores, predict_binary, predict_class,\n"
         "                        accuracy, confusion, majority_class, raw_line)\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(x_fit, p_fit), (x_val, p_val) = d['fit'], d['val']\n"
         "y_fit, y_val = binary_label(p_fit, THRESHOLD), binary_label(p_val, THRESHOLD)\n"
         "print(len(x_fit), len(x_val), 'share of yes:', y_fit.mean().round(3))"),
    md("## 1. Baseline: luôn đoán lớp phổ biến nhất"),
    code("maj = majority_class(y_fit)\n"
         "print('always', maj, '-> validation accuracy', accuracy(np.full(len(y_val), maj), y_val))"),
    md("## 2. Một feature: score s = w·income + b, nói \"có\" khi s > 0,5"),
    code("xf, xv = x_fit[['income']].to_numpy(), x_val[['income']].to_numpy()\n"
         "sc = Standardizer().fit(xf)\n"
         "model = train_scores(sc.transform(xf), torch.tensor(y_fit), device, GD_STEPS, GD_LR)\n"
         "(w,), b = raw_line(model, sc)\n"
         "s_val = scores(model, sc.transform(xv))\n"
         "print(f's = {w:.3f}·income {b:+.3f};  boundary at income = {(0.5 - b) / w:.2f}')\n"
         "print('accuracy', accuracy(predict_binary(s_val), y_val), confusion(predict_binary(s_val), y_val))\n"
         "plt.scatter(xf[:2000, 0], y_fit[:2000] + np.random.uniform(-.05, .05, 2000), s=3, alpha=.4)\n"
         "g = np.linspace(0.5, 15, 50); plt.plot(g, w * g + b, 'orange'); plt.axhline(0.5, ls='--', c='gray')\n"
         "plt.xlabel('median income ($10k)'); plt.ylabel('label / score'); plt.show()"),
    md("## 3. Hai feature: decision boundary là một đường thẳng"),
    code("xf2, xv2 = x_fit[['income', 'house_age']].to_numpy(), x_val[['income', 'house_age']].to_numpy()\n"
         "sc2 = Standardizer().fit(xf2)\n"
         "m2 = train_scores(sc2.transform(xf2), torch.tensor(y_fit), device, GD_STEPS, GD_LR)\n"
         "print('accuracy', accuracy(predict_binary(scores(m2, sc2.transform(xv2))), y_val))"),
    md("## 4. Câu hỏi hiếm: trên 400.000 $?"),
    code("r_fit, r_val = binary_label(p_fit, RARE_THRESHOLD), binary_label(p_val, RARE_THRESHOLD)\n"
         "mr = train_scores(sc2.transform(xf2), torch.tensor(r_fit), device, GD_STEPS, GD_LR)\n"
         "s_r = scores(mr, sc2.transform(xv2))\n"
         "print('always no', accuracy(np.zeros(len(r_val), int), r_val))\n"
         "print('model    ', accuracy(predict_binary(s_r), r_val), confusion(predict_binary(s_r), r_val))"),
    md("## 5. Ba vết nứt\n\n**(1)** score ngoài [0, 1]; **(2)** khu \"đúng quá\" (s > 1) vẫn bị phạt; **(3)** masking khi nhiều lớp."),
    code("s_fit = scores(model, sc.transform(xf))\n"
         "print('validation: s > 1:', (s_val > 1).sum(), '  s < 0:', (s_val < 0).sum())\n"
         "too = (s_fit > 1) & (y_fit == 1)\n"
         "sc_b = Standardizer().fit(xf[~too])\n"
         "m_b = train_scores(sc_b.transform(xf[~too]), torch.tensor(y_fit[~too]), device, GD_STEPS, GD_LR)\n"
         "(wb,), bb = raw_line(m_b, sc_b)\n"
         "print(too.sum(), 'too-correct districts removed: boundary', round((0.5 - bb) / wb, 2),\n"
         "      ' accuracy', accuracy(predict_binary(scores(m_b, sc_b.transform(xv))), y_val))"),
    code("c_fit, c_val = band_label(p_fit), band_label(p_val)\n"
         "mb = train_scores(sc.transform(xf), torch.eye(4, dtype=torch.float64)[c_fit], device, GD_STEPS, GD_LR)\n"
         "pb = predict_class(scores(mb, sc.transform(xv)))\n"
         "print('true     ', np.bincount(c_val, minlength=4))\n"
         "print('predicted', np.bincount(pb, minlength=4), ' accuracy', accuracy(pb, c_val))"),
    md("## 6. Accuracy là một cái cầu thang"),
    code("idx = np.random.default_rng(3).choice(len(xf), 20, replace=False)\n"
         "xs, ys = xf[idx, 0], y_fit[idx]\n"
         "bs = np.linspace(b - 0.6, b + 0.6, 601)\n"
         "acc = [accuracy(((w * xs + bb) > 0.5).astype(int), ys) for bb in bs]\n"
         "mse = [(((w * xs + bb) - ys) ** 2).mean() for bb in bs]\n"
         "fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))\n"
         "ax[0].plot(bs, acc); ax[0].set_title(f'accuracy: {len(set(acc))} levels')\n"
         "ax[1].plot(bs, mse, 'orange'); ax[1].set_title('MSE: smooth'); plt.show()"),
    md("## Thử thách\n\n"
       "1. Train một model **regression trên giá** (cùng hai feature income, house_age, target = `p_fit`), rồi nói \"có\" khi dự đoán > 200.000 $. "
       "Accuracy trên validation so với classifier ở mục 3 thế nào?\n"
       "2. Ở câu hỏi > 400.000 $, đổi ngưỡng từ 0,5 thành 0,3: `predict_binary(s_r, 0.3)`. Bắt được thêm bao nhiêu khu đắt (TP)? "
       "Báo nhầm thêm bao nhiêu (FP)? Accuracy đổi ra sao?\n\n"
       "Đoán trước, rồi chạy."),
    code("# your code here"),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "classification_predicting_categories.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
