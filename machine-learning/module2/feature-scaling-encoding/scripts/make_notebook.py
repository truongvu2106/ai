"""Generate notebooks/feature_scaling_encoding.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Feature Scaling, Encoding, and Preprocessing\n\n"
       "Notebook đi theo câu chuyện trong video: bảng thô có ô trống, thang đo lệch nhau và một cột chữ. "
       "Ta lấp ô trống, scale các cột số, mã hoá cột chữ, và luôn học mọi thống kê từ training set.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997), cùng split seed 42 như các bài trước. "
       "`y` = median house value (đơn vị 100.000 $)."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, LR\n"
         "from src.data import NUMERIC, load_split\n"
         "from src.preprocess import Preprocessor\n"
         "from src.models import least_squares, predict, hessian\n"
         "from src.train import gd_run, scores\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "t_train, y_tr, t_test, y_te = load_split()\n"
         "y_train, y_test = torch.tensor(y_tr).unsqueeze(1), torch.tensor(y_te).unsqueeze(1)\n"
         "t_train.describe()"),
    md("## 1. Ô trống: một NaN làm hỏng cả loss"),
    code("print('missing bedrooms in train:', t_train['bedrooms'].isna().sum())\n"
         "x_nan = Preprocessor(scale='none', encode='none', impute=False).fit(t_train).transform(t_train)\n"
         "_, h = gd_run(x_nan, y_train, LR, device, epochs=1)\n"
         "print('loss at step 1:', h)"),
    md("## 2. Thang đo và gradient descent\n\n"
       "Gradient descent chỉ ổn định khi learning rate < 2 / λ_max (λ: eigenvalue của Hessian 2AᵀA/n)."),
    code("xs = {}\n"
         "for s in ('none', 'standard', 'minmax'):\n"
         "    p = Preprocessor(scale=s, encode='none').fit(t_train)\n"
         "    xs[s] = (p.transform(t_train), p.transform(t_test))\n"
         "    ev = torch.linalg.eigvalsh(hessian(xs[s][0]))\n"
         "    print(f'{s:<9} condition {float(ev[-1] / ev[0]):.3g}   largest stable lr {2 / float(ev[-1]):.3g}')"),
    code("fig, ax = plt.subplots(figsize=(7, 3))\n"
         "for s, lr in (('none', LR), ('standard', LR)):\n"
         "    _, h = gd_run(xs[s][0], y_train, lr, device, epochs=200)\n"
         "    ax.semilogy(h, label=f'{s}, lr={lr}')\n"
         "ax.set_xlabel('step'); ax.set_ylabel('train MSE'); ax.legend(); plt.show()"),
    md("## 3. Scaling không đổi đáp án của least squares"),
    code("for s, (xtr, xte) in xs.items():\n"
         "    th = least_squares(xtr, y_train)\n"
         "    print(f'{s:<9} income weight {float(th[0]):8.4f}   test RMSE {scores(predict(th, xte), y_test)[\"rmse\"]:,.0f} $')"),
    md("## 4. Fit trên train, dùng lại ở mọi nơi"),
    code("p = Preprocessor(scale='standard', encode='none').fit(t_train)\n"
         "print('test means after scaling:', p.transform(t_test).mean(0).numpy().round(3))\n"
         "one = t_test.iloc[[0]]\n"
         "print('with training stats:', p.transform(one)[0, :3].numpy())\n"
         "print('refit on one row   :', Preprocessor(scale='standard', encode='none').fit(one).transform(one)[0, :3].numpy())"),
    md("## 5. Mã hoá cột chữ"),
    code("other = ['INLAND', '<1H OCEAN', 'NEAR OCEAN', 'NEAR BAY', 'ISLAND']\n"
         "for name, p in (('none', Preprocessor(encode='none')), ('ordinal A-Z', Preprocessor(encode='ordinal')),\n"
         "                ('ordinal other', Preprocessor(encode='ordinal', order=other)),\n"
         "                ('one-hot all', Preprocessor(encode='onehot')), ('one-hot drop', Preprocessor(encode='onehot_drop'))):\n"
         "    p.fit(t_train); xtr, xte = p.transform(t_train), p.transform(t_test)\n"
         "    a = torch.cat([xtr, torch.ones(len(xtr), 1, dtype=xtr.dtype)], 1)\n"
         "    th = least_squares(xtr, y_train)\n"
         "    print(f'{name:<14} columns {a.shape[1]:>2}  rank {int(torch.linalg.matrix_rank(a)):>2}'\n"
         "          f'  test RMSE {scores(predict(th, xte), y_test)[\"rmse\"]:,.0f} $')"),
    md("## 6. Cả công thức, rồi vòng lặp train như cũ"),
    code("prep = Preprocessor(scale='standard', encode='onehot_drop').fit(t_train)\n"
         "x_tr, x_te = prep.transform(t_train), prep.transform(t_test)\n"
         "model, h = gd_run(x_tr, y_train, LR, device)\n"
         "with torch.no_grad():\n"
         "    print(prep.feature_names())\n"
         "    print('test:', scores(model(x_te.to(device)), y_test))"),
    md("## Thử thách\n\n"
       "1. Fit scaler trên **toàn bộ** 20.640 khu (train + test) rồi giải least squares. RMSE test có đổi không? Vì sao? "
       "Với ridge regression hay k-NN thì sao?\n"
       "2. Chạy gradient descent trên feature raw với learning rate bằng 1,1 × (2 / λ_max). Dự đoán trước, rồi kiểm tra.\n"
       "3. Cắt (clip) `occupancy` ở percentile 99 của training set trước min-max. Condition number đổi thế nào?"),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "feature_scaling_encoding.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
