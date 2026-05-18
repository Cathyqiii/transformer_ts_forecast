import os
import pandas as pd
import matplotlib.pyplot as plt

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
plt.style.use('default')

COLORS = {
    'MAE': '#1f77b4',
    'RMSE': '#ff7f0e'
}

# Experiment groups
GROUP1 = ["seq96_pred16", "seq96_pred24", "seq96_pred48"]
GROUP2 = ["seq72_pred16", "seq96_pred16", "seq120_pred16"]


def read_exp_metrics(exp_folder):
    csv_path = os.path.join(BASE_DIR, "results", exp_folder, "metrics.csv")
    df = pd.read_csv(csv_path)

    mae = df[df["Metric"] == "Real Oil Temp MAE (℃)"]["Value"].values[0]
    rmse = df[df["Metric"] == "Real Oil Temp RMSE (℃)"]["Value"].values[0]

    return round(float(mae), 4), round(float(rmse), 4)


def draw_line_plot(x_vals, mae_list, rmse_list, xlabel, title, save_name):
    plt.figure(figsize=(10, 5))

    plt.plot(x_vals, mae_list, marker='o', linewidth=2.5, markersize=8,
             color=COLORS['MAE'], label='MAE (℃)')
    plt.plot(x_vals, rmse_list, marker='s', linewidth=2.5, markersize=8,
             color=COLORS['RMSE'], label='RMSE (℃)')

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel('Prediction Error (℃)', fontsize=12)
    plt.title(title, fontsize=13)
    plt.xticks(x_vals, fontsize=11)
    plt.grid(alpha=0.3, linestyle='--')
    plt.legend(fontsize=11)
    plt.tight_layout()

    save_path = os.path.join(BASE_DIR, "results", save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Generated: {save_name}")


def draw_group1():
    pred_lengths = [16, 24, 48]
    mae_list, rmse_list = [], []
    for exp in GROUP1:
        mae, rmse = read_exp_metrics(exp)
        mae_list.append(mae)
        rmse_list.append(rmse)

    draw_line_plot(
        x_vals=pred_lengths,
        mae_list=mae_list,
        rmse_list=rmse_list,
        xlabel='Prediction Length (h)',
        title='Performance vs Prediction Length (SEQ=96)',
        save_name='group1_pred_length.png'
    )


def draw_group2():
    seq_lengths = [72, 96, 120]
    mae_list, rmse_list = [], []
    for exp in GROUP2:
        mae, rmse = read_exp_metrics(exp)
        mae_list.append(mae)
        rmse_list.append(rmse)

    draw_line_plot(
        x_vals=seq_lengths,
        mae_list=mae_list,
        rmse_list=rmse_list,
        xlabel='Input Sequence Length (h)',
        title='Performance vs Input Length (PRED=16)',
        save_name='group2_seq_length.png'
    )


if __name__ == "__main__":
    draw_group1()
    draw_group2()
    print("\nAll plots generated successfully.")