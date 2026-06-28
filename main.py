#!/usr/bin/env python3
"""
Chocolate Sales Forecasting: TTM (fine-tune) vs FlowState (zero-shot)
Daily resolution | CTX_LEN=512 | PRED_LEN=30 | 12 products | 64 exogenous features
"""
import argparse
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from tsfm_public import TimeSeriesPreprocessor, get_model, FlowStateForPrediction
from tsfm_public.toolkit.dataset import ForecastDFDataset

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
TTM_MODEL       = 'ibm-granite/granite-timeseries-ttm-r2'
FLOWSTATE_MODEL = 'ibm-granite/granite-timeseries-flowstate-r1'
CTX_LEN         = 512
PRED_LEN        = 30


# ──────────────────────────────────────────────────────────────────────────────
# Data loading & feature engineering
# ──────────────────────────────────────────────────────────────────────────────
def load_and_prepare(data_path: str):
    df = pd.read_csv(data_path)
    df['Amount'] = df['Amount'].astype(str).str.replace('$', '', regex=False).astype(float)
    df['Order_Date'] = pd.to_datetime(df['Order_Date'], format='mixed', dayfirst=False)
    df['day'] = df['Order_Date'].dt.normalize()

    daily_raw = (
        df.groupby(['day', 'Product'])['Amount']
        .sum().unstack(fill_value=0)
        .reset_index().rename(columns={'day': 'date'})
    )
    date_range = pd.date_range(daily_raw['date'].min(), daily_raw['date'].max(), freq='D')
    daily = (
        daily_raw.set_index('date')
        .reindex(date_range, fill_value=0)
        .reset_index().rename(columns={'index': 'date'})
    )
    products = [c for c in daily.columns if c != 'date']
    print(f'Loaded {len(daily)} days  |  {len(products)} products')
    return daily, products


def engineer_features(daily: pd.DataFrame, products: list):
    daily = daily.copy()

    daily['day_of_week']  = daily['date'].dt.dayofweek
    daily['is_weekend']   = (daily['date'].dt.dayofweek >= 5).astype(int)
    daily['month']        = daily['date'].dt.month
    daily['is_month_end'] = daily['date'].dt.is_month_end.astype(int)
    calendar_cols = ['day_of_week', 'is_weekend', 'month', 'is_month_end']

    lag_roll_cols = []
    for p in products:
        daily[f'lag_7_{p}']          = daily[p].shift(7).fillna(0)
        daily[f'lag_14_{p}']         = daily[p].shift(14).fillna(0)
        daily[f'lag_28_{p}']         = daily[p].shift(28).fillna(0)
        daily[f'rolling_7_mean_{p}'] = daily[p].shift(1).rolling(7, min_periods=1).mean().fillna(0)
        daily[f'rolling_7_std_{p}']  = daily[p].shift(1).rolling(7, min_periods=2).std().fillna(0)
        lag_roll_cols += [f'lag_7_{p}', f'lag_14_{p}', f'lag_28_{p}',
                          f'rolling_7_mean_{p}', f'rolling_7_std_{p}']

    control_cols = calendar_cols + lag_roll_cols
    print(f'Exogenous features: {len(control_cols)}  '
          f'({len(calendar_cols)} calendar + {len(lag_roll_cols)} lag/rolling)')
    return daily, control_cols


def split_data(daily: pd.DataFrame):
    split      = len(daily) - PRED_LEN
    split_date = daily['date'].iloc[split]
    train_df   = daily.iloc[:split].reset_index(drop=True)
    test_df    = daily.iloc[split:].reset_index(drop=True)
    windows    = len(train_df) - CTX_LEN - PRED_LEN + 1
    print(f'Train: {len(train_df)} days  |  Test: {len(test_df)} days  '
          f'(split at {split_date.date()})  |  TTM windows: {windows}')
    return train_df, test_df, split_date


# ──────────────────────────────────────────────────────────────────────────────
# TTM — fine-tune with exogenous features
# ──────────────────────────────────────────────────────────────────────────────
class TTMTrainerWithExog(Trainer):
    """Custom Trainer that fixes the channel shape mismatch that arises when
    ForecastDFDataset with control_columns sends future_values/mask with all
    76 channels, but prediction_channel_indices limits y_hat to 12 targets."""
    def __init__(self, *args, n_targets: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_targets = n_targets

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        n = self.n_targets
        if 'future_values' in inputs and inputs['future_values'] is not None:
            inputs['future_values'] = inputs['future_values'][..., :n]
        if 'future_observed_mask' in inputs and inputs['future_observed_mask'] is not None:
            inputs['future_observed_mask'] = inputs['future_observed_mask'][..., :n]
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)


def run_ttm(train_df, full_df, test_df, products, control_cols, device):
    print('\n── TTM fine-tune ──────────────────────────────────────────────')

    tsp = TimeSeriesPreprocessor(
        timestamp_column='date',
        target_columns=products,
        control_columns=control_cols,
        context_length=CTX_LEN,
        prediction_length=PRED_LEN,
        scaling=True,
        encode_categorical=False,
        scaler_type='standard',
    )
    tsp.train(train_df)

    train_dataset = ForecastDFDataset(
        tsp.preprocess(train_df), timestamp_column='date',
        target_columns=products, control_columns=control_cols,
        context_length=CTX_LEN, prediction_length=PRED_LEN,
    )
    eval_dataset = ForecastDFDataset(
        tsp.preprocess(full_df), timestamp_column='date',
        target_columns=products, control_columns=control_cols,
        context_length=CTX_LEN, prediction_length=PRED_LEN,
    )
    print(f'Train windows: {len(train_dataset)}  |  Eval windows: {len(eval_dataset)}')

    # Load the 96-step main revision (resolution_prefix_tuning=False, no freq_token needed),
    # then patch head to output only PRED_LEN=30 steps via prediction_filter_length.
    # Directly loading with prediction_length=30 picks a revision with resolution_prefix_tuning=True
    # which is incompatible with ForecastDFDataset.
    ttm_model = get_model(
        model_path=TTM_MODEL,
        context_length=CTX_LEN,
        prediction_length=96,
        prediction_channel_indices=list(range(len(products))),
    ).to(device)
    ttm_model.config.prediction_filter_length = PRED_LEN
    ttm_model.prediction_filter_length        = PRED_LEN
    ttm_model.head.prediction_filter_length   = PRED_LEN
    print(f'TTM loaded  |  resolution_prefix_tuning={ttm_model.config.resolution_prefix_tuning}'
          f'  |  output truncated 96 → {PRED_LEN} steps')

    training_args = TrainingArguments(
        output_dir='./ttm-chocolate',
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=1e-3,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        logging_steps=10,
        report_to='none',
    )
    trainer = TTMTrainerWithExog(
        model=ttm_model, args=training_args,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        n_targets=len(products),
    )
    trainer.train()

    # Inference — pass only past tensors; future tensors have 76 channels and cause mismatch
    ttm_model.eval()
    inference_keys = {'past_values', 'past_observed_mask'}

    def tensor_collate(batch):
        return {k: torch.stack([b[k] for b in batch])
                for k in batch[0] if isinstance(batch[0][k], torch.Tensor)}

    loader = DataLoader(eval_dataset, batch_size=16, collate_fn=tensor_collate)
    preds_scaled = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k in inference_keys}
            preds_scaled.append(ttm_model(**batch).prediction_outputs.cpu())
    preds_scaled = torch.cat(preds_scaled).numpy()

    forecast_scaled = preds_scaled[-1]  # last window aligns with test_df
    forecast = tsp.inverse_scale_targets(
        pd.DataFrame(forecast_scaled, columns=products)
    )[products].values

    forecast_df = pd.DataFrame(forecast, columns=products, index=test_df['date'])
    print(f'TTM forecast shape: {forecast_df.shape}')
    return forecast_df


# ──────────────────────────────────────────────────────────────────────────────
# FlowState — zero-shot
# ──────────────────────────────────────────────────────────────────────────────
def run_flowstate(train_df, test_df, products, device):
    print('\n── FlowState zero-shot ────────────────────────────────────────')

    flowstate = FlowStateForPrediction.from_pretrained(
        FLOWSTATE_MODEL, revision='r1.1'
    ).to(device)
    flowstate.eval()
    print(f'FlowState loaded  |  params: {sum(p.numel() for p in flowstate.parameters()):,}')

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[products].values)

    preds_scaled = []
    with torch.no_grad():
        for i in range(len(products)):
            ctx = torch.tensor(
                train_scaled[:, i].reshape(-1, 1, 1), dtype=torch.float32, device=device
            )
            out = flowstate(ctx, scale_factor=0.5, prediction_length=PRED_LEN, batch_first=False)
            preds_scaled.append(out.prediction_outputs[0, :, 0].cpu().numpy())

    fs_scaled = np.array(preds_scaled).T
    forecast = scaler.inverse_transform(fs_scaled)
    forecast_df = pd.DataFrame(forecast, columns=products, index=test_df['date'])
    print(f'FlowState forecast shape: {forecast_df.shape}')
    return forecast_df


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────
def evaluate(test_df, ttm_df, fs_df, products):
    actual = test_df[products].values

    def _eval(pred_df):
        rows = []
        for i, p in enumerate(products):
            mae  = mean_absolute_error(actual[:, i], pred_df.values[:, i])
            mape = mean_absolute_percentage_error(actual[:, i], pred_df.values[:, i]) * 100
            rows.append({'Product': p, 'MAE': mae, 'MAPE (%)': round(mape, 2)})
        df = pd.DataFrame(rows).set_index('Product')
        df.loc['AVERAGE'] = df.mean()
        return df

    ttm_eval = _eval(ttm_df)
    fs_eval  = _eval(fs_df)

    comparison = pd.DataFrame({
        'TTM MAPE (%)': ttm_eval['MAPE (%)'],
        'FlowState MAPE (%)': fs_eval['MAPE (%)'],
    })
    comparison['Winner'] = comparison.apply(
        lambda r: 'TTM' if r['TTM MAPE (%)'] < r['FlowState MAPE (%)'] else 'FlowState', axis=1
    )
    return ttm_eval, fs_eval, comparison


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────
def save_plots(train_df, test_df, ttm_df, fs_df, ttm_eval, fs_eval,
               split_date, products, out_dir='results'):
    os.makedirs(out_dir, exist_ok=True)

    # Forecast comparison — 4×3 grid
    fig, axes = plt.subplots(4, 3, figsize=(18, 14))
    for i, p in enumerate(products):
        ax = axes.flatten()[i]
        ax.plot(train_df['date'], train_df[p] / 1e6, color='gray', linewidth=0.8, label='Train')
        ax.plot(test_df['date'],  test_df[p]  / 1e6, color='black', linewidth=1.5, label='Test')
        ax.plot(ttm_df.index, ttm_df[p] / 1e6, color='royalblue', linestyle='--', linewidth=1.5,
                label=f'TTM ({ttm_eval.loc[p, "MAPE (%)"]:.1f}%)')
        ax.plot(fs_df.index,  fs_df[p]  / 1e6, color='tomato',    linestyle='--', linewidth=1.5,
                label=f'FlowState ({fs_eval.loc[p, "MAPE (%)"]:.1f}%)')
        ax.axvline(split_date, color='green', linestyle=':', alpha=0.5)
        ax.set_title(p, fontsize=9, fontweight='bold')
        ax.set_ylabel('Sales (M)')
        ax.tick_params(axis='x', rotation=45)
        ax.legend(fontsize=6.5)
    plt.suptitle(
        f'TTM vs FlowState — Chocolate Sales Forecast (last {PRED_LEN} days)\n'
        '(MAPE % lower = better)', fontsize=13, y=1.01
    )
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'forecast_comparison.png')
    plt.savefig(p1, dpi=130, bbox_inches='tight')
    plt.close()

    # MAPE bar chart
    fig, ax = plt.subplots(figsize=(12, 5))
    x, w = np.arange(len(products)), 0.35
    b1 = ax.bar(x - w/2, ttm_eval.drop('AVERAGE')['MAPE (%)'], w,
                label='TTM (fine-tune)', color='royalblue', alpha=0.85)
    b2 = ax.bar(x + w/2, fs_eval.drop('AVERAGE')['MAPE (%)'],  w,
                label='FlowState (zero-shot)', color='tomato', alpha=0.85)
    ax.set_xlabel('Product')
    ax.set_ylabel('MAPE (%)')
    ax.set_title('MAPE per Product — TTM vs FlowState (lower = better)')
    ax.set_xticks(x)
    ax.set_xticklabels(products, rotation=35, ha='right', fontsize=8)
    ax.legend()
    ax.bar_label(b1, fmt='%.1f', fontsize=7)
    ax.bar_label(b2, fmt='%.1f', fontsize=7)
    plt.tight_layout()
    p2 = os.path.join(out_dir, 'mape_comparison.png')
    plt.savefig(p2, dpi=130, bbox_inches='tight')
    plt.close()

    print(f'Plots saved → {p1}  |  {p2}')


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Chocolate Sales Forecast: TTM vs FlowState')
    parser.add_argument('--data',   default='Chocolate_Sales.csv',
                        help='Path to Chocolate_Sales.csv (default: ./Chocolate_Sales.csv)')
    parser.add_argument('--device', default=None,
                        help='cuda or cpu (default: auto-detect)')
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    daily, products       = load_and_prepare(args.data)
    daily, control_cols   = engineer_features(daily, products)
    train_df, test_df, split_date = split_data(daily)
    full_df = daily.copy()

    ttm_df = run_ttm(train_df, full_df, test_df, products, control_cols, device)
    fs_df  = run_flowstate(train_df, test_df, products, device)

    ttm_eval, fs_eval, comparison = evaluate(test_df, ttm_df, fs_df, products)
    save_plots(train_df, test_df, ttm_df, fs_df, ttm_eval, fs_eval,
               split_date, products)

    print('\n' + '=' * 62)
    print(f'RESULTS — last {PRED_LEN} days  (MAPE %, lower = better)')
    print('=' * 62)
    print(comparison.to_string())
    print(f'\nAverage MAPE:')
    print(f'  TTM (fine-tune + exog) : {ttm_eval.loc["AVERAGE", "MAPE (%)"]:.2f}%')
    print(f'  FlowState (zero-shot)  : {fs_eval.loc["AVERAGE",  "MAPE (%)"]:.2f}%')


if __name__ == '__main__':
    main()
