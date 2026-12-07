"""Generate notebooks/house_price_prediction.ipynb (run from the lesson folder):
    python scripts/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Project: House Price Prediction\n\n"
       "Notebook đi theo câu chuyện trong video: từ bảng thô của California Housing tới một pipeline dự đoán giá nhà "
       "lưu trong một file. Không có thuật toán mới: chỉ là quy trình.\n\n"
       "1. Nhìn dữ liệu → 2. Khoá test set → 3. Baseline → 4. Mỗi lần một thay đổi (validation quyết định) → "
       "5. Test một lần → 6. Phân tích lỗi → 7. Lưu cả pipeline.\n\n"
       "Dữ liệu: California Housing (điều tra dân số Mỹ 1990, Pace & Barry 1997). `y` = median house value, tính bằng đô."),
    code("import sys, pathlib\n"
         "sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `src` can be imported\n"
         "import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt\n"
         "from src.config import set_seed, get_device, LADDER, NO_CLIP_CHECK, PRICE_CAP\n"
         "from src.data import load_split, SKEWED\n"
         "from src.pipeline import HousePricePipeline, baseline\n"
         "from src.metrics import scores\n"
         "set_seed(); device = get_device(verbose=True)\n"
         "d = load_split()\n"
         "(t_fit, y_fit), (t_val, y_val), (t_test, y_test), (t_train, y_train) = d['fit'], d['val'], d['test'], d['train']\n"
         "print(len(t_fit), len(t_val), len(t_test))"),
    md("## 1. Nhìn dữ liệu trước khi làm model (chỉ trên dữ liệu train)"),
    code("print(t_fit.isna().sum())\n"
         "print('capped prices:', (y_fit > PRICE_CAP).sum(), ' house_age max:', t_fit['house_age'].max())\n"
         "fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))\n"
         "ax[0].hist(y_fit, bins=50); ax[0].set_title('price: the spike at $500,001 is a cap')\n"
         "ax[1].hist(np.log(t_fit['occupancy']), bins=50); ax[1].set_title('log(people per household)')\n"
         "plt.show()\n"
         "for c in SKEWED:\n"
         "    print(f\"{c:<11} skew raw {t_fit[c].skew():6.1f}   log {np.log(t_fit[c]).skew():5.1f}\")"),
    md("## 2. Baseline: đoán cùng một giá cho mọi khu\n\nMAE = mean |y − ŷ|, RMSE = √mean (y − ŷ)², R² = 1 − SSE/SST."),
    code("for name, c in (('mean', baseline(y_fit)), ('median', float(np.median(y_fit)))):\n"
         "    print(name, {k: round(v, 3) for k, v in scores(np.full(len(y_val), c), y_val).items()})"),
    md("## 3. Bậc thang: mỗi nấc thêm MỘT thay đổi, validation quyết định"),
    code("rows = []\n"
         "for name, cfg in LADDER:\n"
         "    pipe = HousePricePipeline(**cfg).fit(t_fit, y_fit)\n"
         "    rows.append({'rung': name, 'columns': pipe.transform(t_fit.head(1)).shape[1], **scores(pipe.predict(t_val).numpy(), y_val)})\n"
         "pd.DataFrame(rows).round(3)"),
    md("Bỏ clip ở đa thức bậc 3 thì sao?"),
    code("p = HousePricePipeline(**NO_CLIP_CHECK).fit(t_fit, y_fit)\n"
         "pv = p.predict(t_val).numpy()\n"
         "w = int(np.argmax(np.abs(pv - y_val)))\n"
         "print(scores(pv, y_val))\n"
         "print('worst district:', t_val.iloc[w].to_dict(), ' predicted', round(pv[w]), ' true', y_val[w])"),
    md("## 4. Mở test set MỘT lần\n\nFit lại công thức đã chọn trên toàn bộ dữ liệu train (fit + validation)."),
    code("chosen = dict(LADDER)['degree_3']\n"
         "final = HousePricePipeline(**chosen).fit(t_train, y_train)\n"
         "pred = final.predict(t_test).numpy()\n"
         "print('baseline', scores(np.full(len(y_test), baseline(y_train)), y_test))\n"
         "print('final   ', scores(pred, y_test))"),
    md("## 5. Phân tích lỗi: model sai ở đâu?"),
    code("err = pred - y_test\n"
         "print('within ±20%:', np.mean(np.abs(err) / y_test < 0.2))\n"
         "bands = pd.cut(y_test, [0, 1e5, 2e5, 3e5, PRICE_CAP + 1, PRICE_CAP + 2], right=False)\n"
         "print(pd.DataFrame({'band': bands, 'error': err}).groupby('band', observed=True)['error'].agg(['count', 'mean']).round(0))\n"
         "plt.scatter(y_test, pred, s=2, alpha=0.3); plt.plot([0, 5e5], [0, 5e5], 'k'); plt.xlabel('true'); plt.ylabel('predicted'); plt.show()"),
    md("## 6. Lưu cả pipeline, load lại, dự đoán một khu mới"),
    code("final.save('pipeline_demo.pt')\n"
         "back = HousePricePipeline.load('pipeline_demo.pt')\n"
         "print('max difference after reload:', float((back.predict(t_test) - final.predict(t_test)).abs().max()))\n"
         "new = pd.DataFrame([{'income': 5.0, 'house_age': 20, 'rooms': 5.5, 'bedrooms': float('nan'), 'population': 1200,\n"
         "                     'occupancy': 2.8, 'latitude': 34.05, 'longitude': -118.25, 'ocean': '<1H OCEAN'}])\n"
         "print(f'predicted: ${float(back.predict(new)[0]):,.0f}')"),
    md("## Thử thách\n\n"
       "1. Train pipeline trên `np.log(y_fit)`, rồi lấy `np.exp` của dự đoán để đổi về đô. RMSE, MAE và tỉ lệ khu trong ±20% "
       "thay đổi thế nào? Sai số trung bình ở khu dưới 100.000 $ và ở khu bị chặn trần thay đổi ra sao?\n"
       "2. Bỏ các khu có giá 500.001 $ khỏi tập fit (chỉ tập fit, KHÔNG bỏ khỏi validation hay test). "
       "Sai số ở các khu bị chặn trần tốt lên hay tệ đi? Vì sao?\n"
       "3. Thử clip ở ±3 và ±8 thay vì ±5. Validation chọn giá trị nào?"),
    code("# your code here"),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "house_price_prediction.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
