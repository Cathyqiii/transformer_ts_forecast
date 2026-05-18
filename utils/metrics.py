import torch


def calculate_mae(y_pred, y_true):
    return torch.mean(torch.abs(y_pred - y_true)).item()


def calculate_rmse(y_pred, y_true):
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2)).item()


