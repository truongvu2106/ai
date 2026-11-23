"""Generate notebooks/linear_regression.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Linear Regression: dự đoán giá nhà từ thu nhập\n\n"
       "Notebook đi theo đúng câu chuyện trong video: một đường thẳng `y_hat = w * x + b`, "
       "hai núm vặn `w` và `b`, và PyTorch tự vặn chúng cho tới khi MSE nhỏ nhất.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997). "
       "`x` = median income (đơn vị 10.000 $), `y` = median house value (đơn vị 100.000 $)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from torch import nn\n"
         "from src.config import set_seed, get_device, LR, EPOCHS\n"
         "from src.data import load_dataframe, load_split, same_income_groups\n"
         "from src.models import build_model, count_parameters\n"
         "from src.train import train_model, evaluate, predict\n"
         "set_seed(); device = get_device(verbose=True)"),
    md("## 1. Dữ liệu là các điểm và tensor"),
    code("df = load_dataframe()\n"
         "x_train, y_train, x_test, y_test = load_split(device)\n"
         "print(len(df), x_train.shape, x_test.shape)\n"
         "plt.scatter(x_train.cpu()[:2000], y_train.cpu()[:2000], s=4, alpha=0.4)\n"
         "plt.xlabel('median income ($10k)'); plt.ylabel('median house value ($100k)'); plt.show()"),
    md("## 2. Một đường thẳng với hai núm vặn\n\nThử tự chọn `w`, `b` và đo MSE trên test set."),
    code("def mse_of_line(w, b):\n"
         "    return float(((w * x_test + b - y_test) ** 2).mean())\n"
         "for w, b in [(0.6, 0.0), (0.3, 1.0)]:\n"
         "    print(f'w={w}, b={b}: test MSE = {mse_of_line(w, b):.3f}')"),
    md("## 3. Để PyTorch tự vặn núm"),
    code("model = build_model('linear').to(device)   # nn.Linear(1, 1), w = b = 0\n"
         "print(model, count_parameters(model), 'parameters')\n"
         "history = train_model(model, x_train, y_train, lr=LR, epochs=EPOCHS)\n"
         "w, b = model.weight.item(), model.bias.item()\n"
         "print(f'w = {w:.4f}, b = {b:.4f}')\n"
         "plt.plot(history); plt.yscale('log'); plt.xlabel('step'); plt.ylabel('training MSE'); plt.show()"),
    md("## 4. Learning rate quá lớn"),
    code("big = build_model('linear').to(device)\n"
         "h_big = train_model(big, x_train, y_train, lr=0.08, epochs=50)\n"
         "plt.plot(h_big); plt.yscale('log'); plt.title('lr = 0.08'); plt.show()"),
    md("## 5. Đọc w và b, so với baseline"),
    code("baseline = build_model('baseline_mean').to(device).fit(y_train)\n"
         "print('baseline:', evaluate(baseline, x_test, y_test))\n"
         "print('line    :', evaluate(model, x_test, y_test))\n"
         "print(f'+$10k income -> +${w * 1e5:,.0f} predicted price')\n"
         "print(f'income $80k -> ${predict(model, 80_000):,.0f}')"),
    code("# Same answer with scikit-learn (closed form)\n"
         "from sklearn.linear_model import LinearRegression\n"
         "sk = LinearRegression().fit(x_train.cpu().numpy(), y_train.cpu().numpy().ravel())\n"
         "print(sk.coef_[0], sk.intercept_)"),
    md("## 6. Đường thẳng sai ở đâu"),
    code("capped = df['median_house_value'] >= 500_001\n"
         "print('capped districts:', int(capped.sum()))\n"
         "print('income $150k ->', f'${predict(model, 150_000):,.0f}')\n"
         "for name, g in same_income_groups(df).items():\n"
         "    print(name, len(g), 'districts, median price', g['median_house_value'].median())\n"
         "print('the line says', f'${predict(model, 40_000):,.0f}', 'for both')"),
    md("## Thử thách\n\n1. Đổi `lr` thành `0.05`, rồi `0.08`. Đoán trước loss curve trông thế nào, rồi chạy để kiểm tra.\n"
       "2. Thử `build_model('linear_no_bias')`: đường bị ép đi qua gốc. MAE và R squared thay đổi ra sao?\n"
       "3. Dùng `get_loader` trong `src/data.py` để train bằng mini-batch thay vì full batch."),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "linear_regression.ipynb"
nbf.write(nb, out)
print("wrote", out)
