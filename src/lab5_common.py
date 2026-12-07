import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Zilele reprezentative alese din setul de test (2018-09-17 -> 2018-09-30)
WORKDAY_DATE = "2018-09-19"   # Miercuri (zi lucrătoare)
WEEKEND_DATE = "2018-09-23"   # Duminică (zi nelucrătoare)

TARGET_DAYS = {
    "Zi lucrătoare (Miercuri)": WORKDAY_DATE,
    "Zi nelucrătoare (Duminică)": WEEKEND_DATE,
}


def load_clean_splits(csv_path="results/lab5/traffic_hourly_clean_splits.csv"):
    """Încarcă seria orară curățată și returnează (df_full, train_df, val_df, test_df)."""
    df = pd.read_csv(csv_path, index_col="date_time", parse_dates=True)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    return df, train_df, val_df, test_df


def compute_metrics(y_true, y_pred):
    """Calculează MAE, RMSE, MAPE (%) și SMAPE (%), ignorând perechile cu NaN."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = np.mean(np.where(denom > 0, np.abs(y_true - y_pred) / denom, 0.0)) * 100
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
        "SMAPE (%)": round(smape, 2),
    }


def evaluate_and_plot_horizons(
    actual_series,
    preds_by_horizon,
    target_dates=TARGET_DAYS,
    model_name="Model",
    segment_label="Global (Test)",
):
    """
    Evaluează și plotează predicțiile unui model pentru orizonturile [1, 6, 24] ore
    pe întregul set primit (`segment_label`) și pe zilele țintă (zi lucrătoare vs. zi nelucrătoare).
    preds_by_horizon: dict {1: pd.Series, 6: pd.Series, 24: pd.Series}
    """
    rows = []
    for h, pred_series in preds_by_horizon.items():
        common_idx = actual_series.index.intersection(pred_series.index)
        valid_idx = common_idx[
            actual_series.loc[common_idx].notna() & pred_series.loc[common_idx].notna()
        ]
        m_all = compute_metrics(actual_series.loc[valid_idx], pred_series.loc[valid_idx])
        rows.append({"Model": model_name, "Segment": segment_label, "Orizont": f"{h}h", **m_all})

        for label, day_str in target_dates.items():
            day_actual = actual_series.loc[day_str]
            day_pred = pred_series.loc[day_str]
            m_day = compute_metrics(day_actual, day_pred)
            rows.append({"Model": model_name, "Segment": label, "Orizont": f"{h}h", **m_day})

    metrics_table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(target_dates), figsize=(15, 4.5), sharey=True)
    colors = {1: "tab:green", 6: "tab:orange", 24: "tab:blue"}

    for ax, (label, day_str) in zip(axes, target_dates.items()):
        day_actual = actual_series.loc[day_str]
        ax.plot(day_actual.index.hour, day_actual.values, label="Real", color="black", linewidth=2)
        for h, pred_series in preds_by_horizon.items():
            day_pred = pred_series.loc[day_str]
            ax.plot(
                day_pred.index.hour,
                day_pred.values,
                label=f"Predicție {h}h",
                color=colors.get(h, None),
                linestyle="--" if h > 1 else "-",
                linewidth=1.6,
            )
        ax.set_title(f"{model_name} — {label} ({day_str})")
        ax.set_xlabel("Ora din zi (0–23)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Volum trafic (vehicule/oră)")
    axes[-1].legend(loc="upper right")
    plt.tight_layout()
    plt.show()

    return metrics_table