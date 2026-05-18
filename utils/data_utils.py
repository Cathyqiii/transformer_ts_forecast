import pandas as pd
import numpy as np
import joblib
import pickle
from config import *
import os
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

from sklearn.preprocessing import StandardScaler


def load_data():
    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["date"])

    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_holiday"] = (df["date"].dt.dayofweek >= 5).astype(int)

    total_len = len(df)
    train_size = int(total_len * 0.8)
    val_size = int(total_len * 0.1)

    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size + val_size]
    test_df = df.iloc[train_size + val_size:]

    features = DYNAMIC_FEATURES + [TARGET]
    scaler = StandardScaler()

    train_data = scaler.fit_transform(train_df[features])
    val_data = scaler.transform(val_df[features])
    test_data = scaler.transform(test_df[features])

    train_static = train_df[STATIC_FEATURES].values
    val_static = val_df[STATIC_FEATURES].values
    test_static = test_df[STATIC_FEATURES].values

    feature_distributions = get_feature_distributions(train_data[:, :-1])

    np.save(os.path.join(PROCESSED_DIR, "train_data.npy"), train_data)
    np.save(os.path.join(PROCESSED_DIR, "val_data.npy"), val_data)
    np.save(os.path.join(PROCESSED_DIR, "test_data.npy"), test_data)

    np.save(os.path.join(PROCESSED_DIR, "train_static.npy"), train_static)
    np.save(os.path.join(PROCESSED_DIR, "val_static.npy"), val_static)
    np.save(os.path.join(PROCESSED_DIR, "test_static.npy"), test_static)

    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "scaler.pkl"))

    with open(os.path.join(PROCESSED_DIR, "feature_distributions.pkl"), "wb") as f:
        pickle.dump(feature_distributions, f)

    df.to_csv(os.path.join(PROCESSED_DIR, "processed_data.csv"), index=False)
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train_df.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val_df.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test_df.csv"), index=False)

    return (train_data, train_static, val_data, val_static,
            test_data, test_static, scaler, feature_distributions)


def get_feature_distributions(feats):
    dist = {}
    for i in range(len(DYNAMIC_FEATURES)):
        dist[i] = (np.mean(feats[:, i]), np.std(feats[:, i]))
    return dist


def robust_input_augmentation(batch_dynamic, distributions, noise_scale=None):
    if not PROBABILISTIC_INPUT:
        return batch_dynamic

    if noise_scale is None:
        noise_scale = AUG_NOISE

    aug = batch_dynamic.clone()
    n_feat = batch_dynamic.shape[-1]

    for i in range(n_feat):
        if i not in distributions:
            continue
        _, sigma = distributions[i]
        noise = torch.normal(0.0, sigma * noise_scale, aug[:, :, i].shape, device=batch_dynamic.device)
        aug[:, :, i] += noise

    return aug


def create_sequences(dynamic_data, static_data):
    min_len = HISTORY_SEQ_LEN + PREDICT_SEQ_LEN
    if len(dynamic_data) < min_len:
        return torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([])

    seqs, targets, statics, masks = [], [], [], []
    max_i = len(dynamic_data) - min_len + 1

    for i in range(max_i):
        seq = dynamic_data[i:i + HISTORY_SEQ_LEN]
        target = dynamic_data[i + HISTORY_SEQ_LEN:i + HISTORY_SEQ_LEN + PREDICT_SEQ_LEN, -1]
        static_seq = static_data[i + HISTORY_SEQ_LEN - 1]
        mask = np.isnan(seq).astype(int)

        seqs.append(seq)
        targets.append(target)
        statics.append(static_seq)
        masks.append(mask)

    return (
        torch.tensor(np.array(seqs), dtype=torch.float32),
        torch.tensor(np.array(targets), dtype=torch.float32),
        torch.tensor(np.array(statics), dtype=torch.float32),
        torch.tensor(np.array(masks), dtype=torch.float32)
    )