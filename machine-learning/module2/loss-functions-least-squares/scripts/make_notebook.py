"""Generate notebooks/loss_functions_least_squares.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Loss Functions and Least Squares\n\n"
       "Notebook đi theo câu chuyện trong video: loss là cách ta định nghĩa \"sai\", MSE chọn mean còn MAE chọn median, "
       "bình phương rất nhạy với outlier, và least squares có nghiệm đóng.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997), cùng split seed 42 như các bài trước. "
       "`y` = median house value (đơn vị 100.000 $)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device\n"
         "from src.data import FEATURE_NAMES, load_split\n"
         "from src.models import build_model, make_loss, least_squares\n"
         "from src.train import train_model, evaluate, add_typos, constant_losses\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "x_train, y_train, x_test, y_test = load_split(device)"),
    md("## 1. Một con số duy nhất: MSE chọn mean, MAE chọn median"),
    code("y = y_train.cpu().double().numpy().ravel()\n"
         "grid = np.linspace(0, 5, 501)\n"
         "mse, mae = constant_losses(y, grid)\n"
         "print('sum of residuals around the mean:', (y - y.mean()).sum())\n"
         "print('argmin MSE', grid[mse.argmin()], ' mean', y.mean())\n"
         "print('argmin MAE', grid[mae.argmin()], ' median', np.median(y))\n"
         "fig, ax = plt.subplots(1, 2, figsize=(10, 3))\n"
         "ax[0].plot(grid, mse); ax[0].set_title('MSE of a constant'); ax[1].plot(grid, mae); ax[1].set_title('MAE of a constant')\n"
         "plt.show()"),
    md("## 2. Ba loss, cùng một vòng lặp\n\nChỉ dòng `loss_fn` thay đổi: `nn.MSELoss`, `nn.L1Loss`, `nn.HuberLoss(delta=1.0)`."),
    code("inc_tr, inc_te = x_train[:, :1], x_test[:, :1]\n"
         "y_bad, rows = add_typos(y_train)   # 1% of prices with an extra zero\n"
         "print(len(rows), 'typos, largest price now', float(y_bad.max()) * 1e5)\n"
         "for name in ('mse', 'mae', 'huber'):\n"
         "    for data, yy in (('clean', y_train), ('typos', y_bad)):\n"
         "        m = build_model(1).to(device).fit_scaler(inc_tr)\n"
         "        train_model(m, inc_tr, yy, name)\n"
         "        a, c = m.raw_weights()\n"
         "        e = evaluate(m, inc_te, y_test)\n"
         "        print(f'{name:<6}{data:<6} slope {float(a[0]):.3f}  test MAE {e[\"mae\"]:9,.0f}  RMSE {e[\"rmse\"]:9,.0f}')"),
    md("## 3. Least squares: nghiệm đóng vs gradient descent"),
    code("theta = least_squares(x_train, y_train)                 # solves (A^T A) theta = A^T y\n"
         "gd = build_model(8).to(device).fit_scaler(x_train)\n"
         "train_model(gd, x_train, y_train, 'mse')\n"
         "a, c = gd.raw_weights()\n"
         "for name, w1, w2 in zip(FEATURE_NAMES, a.cpu(), theta[:-1].cpu()):\n"
         "    print(f'{name:<11} GD {float(w1):+.5f}   closed form {float(w2):+.5f}')"),
    code("# The residual is orthogonal to every feature column\n"
         "A = torch.cat([x_train.double(), torch.ones(len(x_train), 1, dtype=torch.float64, device=device)], 1)\n"
         "r = y_train.double().flatten() - A @ theta\n"
         "print('A^T r / n =', (A.T @ r / len(r)).cpu().numpy().round(10))\n"
         "plt.hist(r.cpu().numpy(), bins=60); plt.title('least-squares residuals ($100k)'); plt.show()"),
    md("## Thử thách\n\n"
       "1. Đổi `HUBER_DELTA` trong `src/config.py` (0.25, 0.5, 2.0). Đường Huber nghiêng về MSE hay MAE?\n"
       "2. Tăng `TYPO_FRACTION` lên 5%. MSE lệch bao nhiêu? MAE thì sao?\n"
       "3. Thêm một cột trùng lặp (ví dụ `rooms * 2`) rồi gọi `least_squares`. Chuyện gì xảy ra? Thử `torch.linalg.lstsq`."),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "loss_functions_least_squares.ipynb"
nbf.write(nb, out)
print("wrote", out)
