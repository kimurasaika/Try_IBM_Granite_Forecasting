# Chocolate Sales Forecasting — TTM vs FlowState

Comparing two IBM Granite time-series foundation models on daily chocolate product sales:
- **TTM** (fine-tuned, with exogenous features) vs **FlowState** (zero-shot)
- 12 products · daily resolution · CTX=512 days · PRED=30 days
- Exogenous features: calendar (4) + lag 7/14/28 + rolling mean/std per product (60) = **64 control columns**

---

## Dataset

**Chocolate Sales in 2022/2023** — 200,000 orders, 12 products, Jan 2022 – Dec 2023

Download from Kaggle:
[https://www.kaggle.com/datasets/arjunmehta1992/chocolate-sales-in-20222023](https://www.kaggle.com/datasets/arjunmehta1992/chocolate-sales-in-20222023)

> The dataset is **not included** in this repository (file size ~18 MB).  
> Place `Chocolate_Sales.csv` in the project root before running.

---

## Models

| Model | HuggingFace | Mode |
|---|---|---|
| TinyTimeMixer (TTM) | [ibm-granite/granite-timeseries-ttm-r2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) | Fine-tune (10 epochs) |
| FlowState | [ibm-granite/granite-timeseries-flowstate-r1](https://huggingface.co/ibm-granite/granite-timeseries-flowstate-r1) | Zero-shot |

Both models are downloaded automatically from HuggingFace on first run.

---

## Results

Last 30 days of 2023 (Dec 2 – Dec 31) · MAPE % lower = better

| Product | TTM MAPE (%) | FlowState MAPE (%) | Winner |
|---|---|---|---|
| 70% Dark Bar | 11.84 | 12.77 | TTM |
| 85% Dark Bar | 29.62 | 30.45 | TTM |
| Almond Crunch Bar | 33.61 | 31.86 | FlowState |
| Choco Coins Bag | 33.41 | 33.84 | TTM |
| Hazelnut Milk Bar | 31.80 | 34.35 | TTM |
| Milk Classic Bar | 19.40 | 21.38 | TTM |
| Mint Dark Bar | 21.41 | 22.30 | TTM |
| Mixed Assortment Box | 17.99 | 17.85 | FlowState |
| Pralines Gift Box | 20.26 | 19.54 | FlowState |
| Salted Caramel Bar | 39.69 | 34.62 | FlowState |
| Truffle Gift Box | 13.15 | 15.42 | TTM |
| White Choco Bar | 26.90 | 28.76 | TTM |
| **AVERAGE** | **24.92** | **25.26** | **TTM** |

TTM wins 8/12 products. Fine-tuning with exogenous features gives a small but consistent edge over zero-shot FlowState.

### Forecast plots

![Forecast comparison](results/forecast_comparison.png)

![MAPE comparison](results/mape_comparison.png)

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place dataset in project root
#    Chocolate_Sales.csv  ← download from Kaggle link above

# 3. Run
python main.py

# Optional: specify custom data path or device
python main.py --data /path/to/Chocolate_Sales.csv --device cuda
```

Outputs are saved to `results/forecast_comparison.png` and `results/mape_comparison.png`.  
Model checkpoints are saved to `ttm-chocolate/` (excluded from git).

---

## Project Structure

```
.
├── main.py                  # Full pipeline — data → features → TTM → FlowState → eval → plots
├── requirements.txt
├── results/
│   ├── forecast_comparison.png
│   └── mape_comparison.png
├── chocolate_forecast.ipynb # Original exploration notebook
└── README.md
```

---

## References

- **TinyTimeMixer (TTM)**: Ekambaram et al., *Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series*, NeurIPS 2024. [arXiv:2401.03955](https://arxiv.org/abs/2401.03955)
- **granite-tsfm** (IBM): [https://github.com/ibm-granite/granite-tsfm](https://github.com/ibm-granite/granite-tsfm)
