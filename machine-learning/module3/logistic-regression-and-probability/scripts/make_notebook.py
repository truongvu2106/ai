"""Generate notebooks/logistic_regression_and_probability.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Logistic Regression and Probability\n\n"
       "Notebook đi theo câu chuyện trong video. Cùng các khu dân cư California và cùng câu hỏi như bài trước: "
       "**giá nhà trung vị có trên 200.000 $ không?** Bài trước dùng `nn.Linear` + MSE trên nhãn 0/1 và thấy ba vết nứt.\n\n"
       "Hôm nay: giữ `nn.Linear`, thêm **sigmoid** để ra xác suất, và đổi loss thành **cross-entropy** (maximum likelihood)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, THRESHOLD, RARE_THRESHOLD, GD_STEPS, GD_LR, BANDS\n"
         "from src.data import load_split, binary_label, band_label\n"
         "from src.models import (Standardizer, train_logistic, train_sigmoid_mse, train_softmax, logits, predict_proba,\n"
         "                        sigmoid, softmax, predict, accuracy, log_loss, confusion, calibration, raw_line)\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(x_fit, p_fit), (x_val, p_val) = d['fit'], d['val']\n"
         "y_fit, y_val = binary_label(p_fit, THRESHOLD), binary_label(p_val, THRESHOLD)\n"
         "print(len(x_fit), len(x_val), 'share of yes:', y_fit.mean().round(3))"),
    md("## 1. Sigmoid: từ score sang xác suất\n\nσ(z) = 1 / (1 + e^(−z)); σ(0) = 0,5; σ(−z) = 1 − σ(z)."),
    code("z = np.linspace(-6, 6, 200)\n"
         "plt.plot(z, sigmoid(z)); plt.axhline(0.5, ls='--', c='gray'); plt.xlabel('z (logit)'); plt.ylabel('σ(z)'); plt.show()"),
    md("## 2. Train bằng cross-entropy (`nn.BCEWithLogitsLoss`)"),
    code("xf, xv = x_fit[['income']].to_numpy(), x_val[['income']].to_numpy()\n"
         "sc = Standardizer().fit(xf)\n"
         "curve = []\n"
         "model = train_logistic(sc.transform(xf), torch.tensor(y_fit), device, GD_STEPS, GD_LR, record=curve)\n"
         "(w,), b = raw_line(model, sc)\n"
         "p_val = predict_proba(model, sc.transform(xv))\n"
         "print(f'z = {w:.3f}·income {b:+.3f};  boundary (p = 0.5) at income = {-b / w:.2f}')\n"
         "print(f'loss {curve[0]:.3f} -> {curve[-1]:.3f};  validation accuracy {accuracy(predict(p_val), y_val):.3f},'\n"
         "      f' log loss {log_loss(p_val, y_val):.3f}')\n"
         "plt.plot(curve); plt.xlabel('step'); plt.ylabel('cross-entropy'); plt.show()"),
    md("## 3. Odds và log-odds\n\nz là log-odds: tăng income 1 đơn vị (10.000 $) thì odds nhân e^w."),
    code("print('odds ratio e^w =', round(float(np.exp(w)), 2))\n"
         "for inc in (4, 5, 8, 9):\n"
         "    zz = w * inc + b\n"
         "    print(inc, ' p =', round(float(sigmoid(zz)), 3), ' odds =', round(float(np.exp(zz)), 2))"),
    md("## 4. Vì sao không dùng MSE trên sigmoid? Cùng một điểm xuất phát sai"),
    code("for name, trainer in (('cross-entropy', train_logistic), ('MSE on sigmoid', train_sigmoid_mse)):\n"
         "    trace = []\n"
         "    trainer(sc.transform(xf), torch.tensor(y_fit), device, 300, GD_LR, init=(-4.0, 0.0), trace=trace)\n"
         "    zv = sc.transform(xv).numpy()[:, 0]\n"
         "    acc = [accuracy(predict(sigmoid(wt * zv + bt)), y_val) for wt, bt in trace]\n"
         "    plt.plot(acc, label=name)\n"
         "plt.axhline(0.7, ls='--', c='gray'); plt.legend(); plt.xlabel('step'); plt.ylabel('validation accuracy'); plt.show()"),
    md("## 5. Xác suất có thật thà không? Reliability diagram"),
    code("rows, ece = calibration(p_val, y_val, 10)\n"
         "mp = [r['mean_p'] for r in rows if r['n']]; fy = [r['frac_yes'] for r in rows if r['n']]\n"
         "plt.plot([0, 1], [0, 1], '--', c='gray'); plt.plot(mp, fy, 'o-')\n"
         "plt.xlabel('mean predicted p'); plt.ylabel('fraction really yes'); plt.show()\n"
         "print('average gap (ECE):', round(ece * 100, 1), 'percentage points')"),
    md("## 6. Xác suất trước, quyết định sau: câu hỏi > 400.000 $"),
    code("xf2, xv2 = x_fit[['income', 'house_age']].to_numpy(), x_val[['income', 'house_age']].to_numpy()\n"
         "r_fit, r_val = binary_label(p_fit, RARE_THRESHOLD), binary_label(p_val, RARE_THRESHOLD)\n"
         "sc2 = Standardizer().fit(xf2)\n"
         "mr = train_logistic(sc2.transform(xf2), torch.tensor(r_fit), device, GD_STEPS, GD_LR)\n"
         "pr = predict_proba(mr, sc2.transform(xv2))\n"
         "for cut in (0.5, 0.3, 0.2):\n"
         "    print(cut, confusion(predict(pr, cut), r_val))"),
    md("## 7. Nhiều lớp: softmax + cross-entropy (`nn.CrossEntropyLoss`)"),
    code("c_fit, c_val = band_label(p_fit), band_label(p_val)\n"
         "ms = train_softmax(sc.transform(xf), torch.tensor(c_fit), len(BANDS) + 1, device, GD_STEPS, GD_LR)\n"
         "ps = softmax(logits(ms, sc.transform(xv)))\n"
         "print('true     ', np.bincount(c_val, minlength=4))\n"
         "print('predicted', np.bincount(ps.argmax(1), minlength=4), ' accuracy', round(accuracy(ps.argmax(1), c_val), 3))"),
    md("## 8. Thử thách\n\n"
       "1. Ở câu hỏi > 400.000 $, thay vì hạ ngưỡng, đặt `pos_weight = 3` trong `nn.BCEWithLogitsLoss` "
       "(sửa `train_logistic` hoặc viết một bản riêng). Bắt được bao nhiêu khu đắt, báo nhầm bao nhiêu, so với ngưỡng 0,2?\n"
       "2. Vẽ lại reliability diagram cho model có `pos_weight`: xác suất còn thật thà không? Vì sao?\n\n"
       "Đoán trước, rồi chạy."),
    code("# your code here"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "logistic_regression_and_probability.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
