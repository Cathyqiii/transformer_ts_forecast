import pandas as pd
import sys
import os
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(".")

from config import *
from utils.data_utils import load_data, create_sequences
from utils.metrics import calculate_mae, calculate_rmse
from model.VariableSparseTransformer import VariableSparseTransformer

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

SAVE_FOLDER = RESULTS_DIR
os.makedirs(SAVE_FOLDER, exist_ok=True)


def predict():
    model_path = BEST_MODEL_PATH

    train_data, train_static, val_data, val_static, test_data, test_static, scaler, feature_distributions = load_data()
    test_x, test_y, test_static_seq, test_masks = create_sequences(test_data, test_static)

    if len(test_x) == 0:
        print("Test set is too small for prediction.")
        return

    model = VariableSparseTransformer(
        input_size=test_x.size(-1),
        hidden_size=HIDDEN_DIM,
        num_heads=HEAD_NUM,
        pred_len=PREDICT_SEQ_LEN,
        num_layers=NUM_LAYERS,
        dropout=DROP_RATE,
        use_quantile_output=QUANTILE_OUTPUT
    ).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_trues = []
    with torch.no_grad():
        for i in range(0, len(test_x), BATCH_SIZE):
            batch_x = test_x[i:i + BATCH_SIZE].to(DEVICE)
            batch_y = test_y[i:i + BATCH_SIZE].to(DEVICE)

            outputs, _, _ = model(batch_x)
            all_preds.append(outputs[:, :, 1].cpu())
            all_trues.append(batch_y.cpu())

    all_preds = torch.cat(all_preds)
    all_trues = torch.cat(all_trues)

    mae_norm = calculate_mae(all_preds, all_trues)
    rmse_norm = calculate_rmse(all_preds, all_trues)

    mean = scaler.mean_[-1]
    std = scaler.scale_[-1]
    preds_denorm = all_preds.numpy() * std + mean
    trues_denorm = all_trues.numpy() * std + mean

    pred_tensor = torch.tensor(preds_denorm)
    true_tensor = torch.tensor(trues_denorm)
    mae_real = calculate_mae(pred_tensor, true_tensor)
    rmse_real = calculate_rmse(pred_tensor, true_tensor)

    print("\n" + "=" * 60)
    print("Test Set Prediction Metrics")
    print(f"Normalized MAE:  {mae_norm:.4f}")
    print(f"Normalized RMSE: {rmse_norm:.4f}")
    print(f"Real Oil Temp MAE:  {mae_real:.4f} ℃")
    print(f"Real Oil Temp RMSE: {rmse_real:.4f} ℃")
    print("=" * 60)

    metrics_df = pd.DataFrame({
        "Metric": ["Normalized MAE", "Normalized RMSE", "Real Oil Temp MAE (℃)", "Real Oil Temp RMSE (℃)"],
        "Value": [round(mae_norm, 4), round(rmse_norm, 4), round(mae_real, 4), round(rmse_real, 4)]
    })
    metrics_df.to_csv(os.path.join(SAVE_FOLDER, "metrics.csv"), index=False)

    plt.figure(figsize=(16, 6))
    plt.plot(all_trues[:1000, 0], label="True OT (Normalized)", color="#1f77b4", linewidth=2)
    plt.plot(all_preds[:1000, 0], label="Predicted OT (Normalized)", color="#ff7f0e", linewidth=2)
    plt.xlabel("Time Step", fontsize=12)
    plt.ylabel("Normalized OT", fontsize=12)
    plt.title("Oil Temperature Prediction", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_FOLDER, "pred.png"), dpi=300)
    plt.close()

    res = pd.DataFrame({
        "True Value (℃)": trues_denorm.flatten(),
        "Predicted Value (℃)": preds_denorm.flatten()
    })
    res.to_csv(os.path.join(SAVE_FOLDER, "results.csv"), index=False)

    print(f"\nPrediction finished! Results saved to: {SAVE_FOLDER}")


if __name__ == "__main__":
    predict()