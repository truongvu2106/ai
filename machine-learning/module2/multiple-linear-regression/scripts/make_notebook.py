"""Generate notebooks/multiple_linear_regression.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Multiple Linear Regression: học từ nhiều feature\n\n"
       "Notebook đi theo đúng câu chuyện trong video: thêm feature cho model, standardize, "
       "đọc weight khi các feature khác giữ nguyên, và so với model một feature.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997). "
       "`X` có 8 cột, `y` = median house value (đơn vị 100.000 $)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, LR, EPOCHS\n"
         "from src.data import FEATURE_NAMES, load_dataframe, load_split\n"
         "from src.models import build_model, count_parameters\n"
         "from src.train import train_model, evaluate\n"
         "set_seed(); device = get_device(verbose=True)"),
    md("## 1. Một bảng, tám feature"),
    code("x_train, y_train, x_test, y_test = load_split(device)\n"
         "print(x_train.shape, y_train.shape, x_test.shape)\n"
         "for j, name in enumerate(FEATURE_NAMES):\n"
         "    print(f'{name:<11} mean {x_train[:, j].mean():10.2f}   std {x_train[:, j].std():10.2f}')"),
    md("## 2. Không standardize: loss nổ hoặc bò\n\nCùng model, cùng vòng lặp, chỉ khác là feature thô."),
    code("for lr in (1e-6, 1e-7):\n"
         "    m = build_model('multiple_raw').to(device)\n"
         "    h = train_model(m, x_train, y_train, lr=lr, epochs=12 if lr == 1e-6 else 1000)\n"
         "    print(f'lr={lr:g}: loss {h[0]:.2f} -> {h[-1]:.3g}')"),
    md("## 3. Standardize bằng mean/std của training set, rồi train"),
    code("model = build_model('multiple').to(device).fit_scaler(x_train)   # mean, std from x_train only\n"
         "print(model.linear, count_parameters(model), 'parameters')\n"
         "history = train_model(model, x_train, y_train, lr=LR, epochs=EPOCHS)\n"
         "plt.plot(history); plt.yscale('log'); plt.xlabel('step'); plt.ylabel('training MSE'); plt.show()"),
    md("## 4. Đọc weight"),
    code("w_std = model.linear.weight.detach().flatten().cpu()\n"
         "a_raw, c_raw = model.raw_weights()\n"
         "plt.bar(FEATURE_NAMES, w_std); plt.xticks(rotation=45); plt.title('standardized weights'); plt.show()\n"
         "for name, w in zip(FEATURE_NAMES, a_raw.cpu()):\n"
         "    print(f'{name:<11} {float(w) * 1e5:+12,.0f} $ per unit, others held fixed')"),
    code("# The same feature alone (simple regression) can have another sign\n"
         "from sklearn.linear_model import LinearRegression\n"
         "X, Y = x_train.cpu().numpy(), y_train.cpu().numpy().ravel()\n"
         "for j in (FEATURE_NAMES.index('rooms'), FEATURE_NAMES.index('bedrooms')):\n"
         "    alone = LinearRegression().fit(X[:, [j]], Y).coef_[0]\n"
         "    print(FEATURE_NAMES[j], 'alone', round(alone * 1e5), '$  | among 8:', round(float(a_raw[j]) * 1e5), '$')"),
    md("## 5. Trên test set: baseline, một feature, tám feature"),
    code("baseline = build_model('baseline_mean').to(device).fit(y_train)\n"
         "one = build_model('income_only').to(device).fit_scaler(x_train[:, :1])\n"
         "train_model(one, x_train[:, :1], y_train)\n"
         "print('baseline  ', evaluate(baseline, x_test, y_test))\n"
         "print('income    ', evaluate(one, x_test[:, :1], y_test))\n"
         "print('8 features', evaluate(model, x_test, y_test))\n"
         "sk = LinearRegression().fit(X, Y)\n"
         "print('scikit-learn closed form matches:', np.allclose(sk.coef_, a_raw.cpu().numpy(), atol=1e-3))"),
    md("## Thử thách\n\n"
       "1. Không standardize: tìm learning rate lớn nhất mà loss không nổ (thử giữa `1e-7` và `1e-6`).\n"
       "2. Thêm `ocean_proximity` bằng one-hot encoding (`pd.get_dummies`) rồi train lại. R squared lên bao nhiêu?\n"
       "3. Bỏ `population` (weight gần 0). Test error đổi thế nào?"),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "multiple_linear_regression.ipynb"
nbf.write(nb, out)
print("wrote", out)
