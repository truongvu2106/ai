"""Generate notebooks/polynomial_regression.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Polynomial Regression and Nonlinear Relationships\n\n"
       "Notebook đi theo câu chuyện trong video: giá nhà theo vĩ độ không phải đường thẳng. "
       "Ta uốn model tuyến tính bằng feature mới (x, x², x³...), scale trước khi luỹ thừa, "
       "và để validation set chọn bậc.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997). Test set giống các bài trước; "
       "16.512 khu train được chia thành 13.210 khu để fit và 3.302 khu validation. `y` = median house value (đơn vị 100.000 $)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, PRICE_UNIT\n"
         "from src.data import load_split, column\n"
         "from src.features import Standardizer, poly_features, poly_features_multi, n_poly_columns\n"
         "from src.models import least_squares, predict, hessian, build_model\n"
         "from src.train import fit_degree, rmse, r2, train_model\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(x_fit, y_fit), (x_val, y_val), (x_test, y_test) = d['fit'], d['val'], d['test']\n"
         "lat_fit, lat_val, lat_test = (column(x, 'latitude') for x in (x_fit, x_val, x_test))\n"
         "print(len(x_fit), len(x_val), len(x_test))"),
    md("## 1. Một đường thẳng bỏ sót hình dạng"),
    code("grid = torch.linspace(float(lat_fit.min()), float(lat_fit.max()), 300, dtype=torch.float64).unsqueeze(1)\n"
         "fig, ax = plt.subplots(figsize=(8, 4))\n"
         "ax.scatter(lat_fit[::10], y_fit[::10] * PRICE_UNIT, s=3, alpha=0.3, color='gray')\n"
         "for deg in (1, 2, 10):\n"
         "    f = fit_degree(lat_fit, y_fit, deg)\n"
         "    ax.plot(grid, f(grid) * PRICE_UNIT, label=f'degree {deg}: validation R² {r2(f(lat_val), y_val):.3f}')\n"
         "ax.set_xlabel('latitude'); ax.set_ylabel('price ($)'); ax.legend(); plt.show()"),
    md("## 2. Vẫn là linear regression\n\n"
       "ŷ = w₁x + w₂x² + … + w_d x^d + b: phi tuyến theo x, nhưng **tuyến tính theo w**. "
       "Vẫn là `nn.Linear`, vẫn là least squares, chỉ đổi cột đầu vào."),
    code("z = Standardizer().fit(lat_fit).transform(lat_fit)\n"
         "print(poly_features(z[:3], 3))\n"
         "print(build_model(3))"),
    md("## 3. Scale trước khi luỹ thừa"),
    code("for deg in (1, 2, 3, 6):\n"
         "    for name, v in (('raw', lat_fit), ('standardized', z)):\n"
         "        ev = torch.linalg.eigvalsh(hessian(poly_features(v, deg)))\n"
         "        print(f'degree {deg} {name:<13} lambda_min {float(ev[0]):.2e}  condition {float(ev[-1] / ev[0]):.2e}')\n"
         "print('corr(x, x²) raw:', float(torch.corrcoef(torch.cat([lat_fit, lat_fit**2], 1).T)[0, 1]))\n"
         "print('corr(z, z²) standardized:', float(torch.corrcoef(torch.cat([z, z**2], 1).T)[0, 1]))"),
    md("Với dữ liệu raw, từ bậc 3 trở lên, λ_min nhỏ tới mức float64 không phân biệt được với 0 (có khi còn âm vì sai số làm tròn)."),
    md("## 4. Gradient descent: cùng vòng lặp, nhưng nhiều luỹ thừa thì chậm hơn"),
    code("y_dev = y_fit.to(device)\n"
         "for deg in (2, 3, 4):\n"
         "    xp = poly_features(z, deg)\n"
         "    best = float(((predict(least_squares(xp, y_fit), xp) - y_fit) ** 2).mean())\n"
         "    lr = 0.9 * 2 / float(torch.linalg.eigvalsh(hessian(xp))[-1])\n"
         "    h = train_model(build_model(deg).to(device), xp.to(device), y_dev, lr, 20000, target=best)\n"
         "    print(f'degree {deg}: lr {lr:.4f}, {len(h)} steps to reach the least-squares loss')"),
    md("## 5. Hai mươi khu: underfitting và overfitting"),
    code("i = np.random.default_rng(15).choice(len(x_fit), 20, replace=False)\n"
         "xs, ys = lat_fit[i], y_fit[i]\n"
         "fig, ax = plt.subplots(figsize=(8, 4))\n"
         "ax.scatter(xs, ys * PRICE_UNIT, color='k', zorder=3)\n"
         "for deg in (1, 2, 12):\n"
         "    f = fit_degree(xs, ys, deg)\n"
         "    ax.plot(grid, f(grid) * PRICE_UNIT, label=f'degree {deg}: fit {rmse(f(xs), ys):,.0f} $, validation {rmse(f(lat_val), y_val):,.0f} $')\n"
         "ax.set_ylim(-2e5, 7e5); ax.legend(fontsize=8); plt.show()"),
    md("## 6. Validation set chọn bậc (test set chỉ dùng một lần)"),
    code("fits, vals = [], []\n"
         "for deg in range(11):\n"
         "    f = fit_degree(lat_fit, y_fit, deg)\n"
         "    fits.append(rmse(f(lat_fit), y_fit)); vals.append(rmse(f(lat_val), y_val))\n"
         "best = int(np.argmin(vals))\n"
         "plt.plot(fits, 'o-', label='fit'); plt.plot(vals, 'o-', label='validation'); plt.xlabel('degree'); plt.ylabel('RMSE ($)'); plt.legend(); plt.show()\n"
         "print('best degree:', best, ' test RMSE (once):', rmse(fit_degree(lat_fit, y_fit, best)(lat_test), y_test))"),
    md("## 7. Tám feature: số cột bùng nổ, và một khu nằm ngoài vùng train"),
    code("s = Standardizer().fit(x_fit)\n"
         "zf, zv = s.transform(x_fit), s.transform(x_val)\n"
         "for deg in (1, 2, 3):\n"
         "    th = least_squares(poly_features_multi(zf, deg), y_fit)\n"
         "    yv = predict(th, poly_features_multi(zv, deg))\n"
         "    err = (yv - y_val).abs().flatten() * PRICE_UNIT\n"
         "    w = int(err.argmax())\n"
         "    print(f'degree {deg}: {n_poly_columns(8, deg)} columns, validation RMSE {rmse(yv, y_val):,.0f} $, '\n"
         "          f'median error {float(err.median()):,.0f} $, worst district occupancy {float(x_val[w, 5]):.0f} -> {float(yv[w]) * PRICE_UNIT:,.0f} $')"),
    md("## Thử thách\n\n"
       "1. Trên 20 khu ở phần 5, bậc nào cho validation RMSE nhỏ nhất? Đoán trước, rồi chạy vòng lặp bậc 0 tới 12.\n"
       "2. Ở phần 7, cắt (clip) mỗi feature đã standardize vào khoảng [-5, 5] trước khi tạo luỹ thừa. "
       "Validation RMSE của bậc 2 thay đổi thế nào? Vì sao?\n"
       "3. Thay latitude bằng income. Bậc tốt nhất là bao nhiêu? Quan hệ này cong nhiều hay ít?"),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "polynomial_regression.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
