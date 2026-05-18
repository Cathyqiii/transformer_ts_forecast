import sys
import os
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

from config import *
from utils.data_utils import load_data, create_sequences, robust_input_augmentation
from utils.metrics import calculate_mae, calculate_rmse
from model.VariableSparseTransformer import VariableSparseTransformer


def trend_aware_loss(y_pred, y_true, quantiles, alpha=0.8, beta=0.1):
    q_loss = 0.0
    for i, q in enumerate(quantiles):
        error = y_true - y_pred[:, :, i]
        q_loss += torch.max(q * error, (q - 1) * error).mean()
    q_loss /= len(quantiles)

    mse_loss = torch.mean((y_pred[:, :, 1] - y_true) ** 2)
    pred_diff = y_pred[:, 1:, 1] - y_pred[:, :-1, 1]
    true_diff = y_true[:, 1:] - y_true[:, :-1]
    trend_loss = torch.mean((pred_diff - true_diff) ** 2)

    return (1 - alpha - beta) * q_loss + alpha * mse_loss + beta * trend_loss


def train_epoch(model, train_loader, criterion, optimizer, device, feature_distributions):
    model.train()
    total_loss = 0
    pbar = tqdm(train_loader, desc="Training", file=sys.stdout)

    for batch_x, batch_y, batch_static, _ in pbar:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        batch_x_aug = robust_input_augmentation(batch_x, feature_distributions)

        optimizer.zero_grad()
        outputs, _, _ = model(batch_x_aug)
        loss = criterion(outputs, batch_y, QUANTILES)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device, scaler):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validating", file=sys.stdout)
        for batch_x, batch_y, _, _ in pbar:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            outputs, _, _ = model(batch_x)
            loss = criterion(outputs, batch_y, QUANTILES)
            total_loss += loss.item()

            all_preds.append(outputs[:, :, 1].cpu())
            all_targets.append(batch_y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    mae = calculate_mae(all_preds, all_targets)
    rmse = calculate_rmse(all_preds, all_targets)

    return total_loss / len(val_loader), {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}


def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_data, train_static, val_data, val_static, _, _, scaler, feature_distributions = load_data()
    train_x, train_y, train_static_seq, train_mask = create_sequences(train_data, train_static)
    val_x, val_y, val_static_seq, val_mask = create_sequences(val_data, val_static)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x, train_y, train_static_seq, train_mask),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(val_x, val_y, val_static_seq, val_mask),
        batch_size=BATCH_SIZE, shuffle=False
    )

    model = VariableSparseTransformer(
        input_size=train_x.size(-1),
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        pred_len=PRED_LEN,
        dropout=DROPOUT,
        num_layers=NUM_LAYERS,
        top_k=TOP_K,
        use_quantile_output=USE_QUANTILE_OUTPUT
    ).to(DEVICE)

    criterion = trend_aware_loss
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, min, factor=0.5, patience=3)

    best_val_loss = float('inf')
    early_stopping_counter = 0
    train_losses = []
    val_losses = []

    print("=== Training Configuration ===")
    print(f"Seq Len: {SEQ_LEN} | Pred Len: {PRED_LEN}")
    print(f"Train Samples: {len(train_x)} | Val Samples: {len(val_x)}")

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE, feature_distributions)
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, DEVICE, scaler)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"MAE: {val_metrics['MAE']} | RMSE: {val_metrics['RMSE']}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("Best model saved")
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= 4:
                print("Early stopping")
                break

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"), dpi=300)
    plt.close()

    print(f"\nTraining finished. Best loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    train()