import torch
import os

# 序列配置
SEQ_LEN = 72
PRED_LEN = 16
EXP_NAME = f"seq{SEQ_LEN}_pred{PRED_LEN}"


# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "ETTh1.csv")

RESULTS_DIR = os.path.join(BASE_DIR, "results", EXP_NAME)
MODEL_CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints", EXP_NAME)
BEST_MODEL_PATH = os.path.join(MODEL_CHECKPOINT_DIR, "best_model.pth")

CHECKPOINT_DIR = MODEL_CHECKPOINT_DIR
MODEL_SAVE_PATH = BEST_MODEL_PATH

# 数据特征
DYNAMIC_FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
STATIC_FEATURES = ["hour", "dayofweek", "month", "is_holiday"]
TARGET = "OT"

KNOWN_FEATURES = STATIC_FEATURES
UNKNOWN_FEATURES = DYNAMIC_FEATURES

# 模型结构
MODEL_TYPE = "VariableSparseTransformer"
SPARSE_TOP_K = 10
QUANTILE_OUTPUT = True

HIDDEN_DIM = 128
HEAD_NUM = 4
DROP_RATE = 0.15
NUM_LAYERS = 1

HIDDEN_SIZE = HIDDEN_DIM
NUM_HEADS = HEAD_NUM
DROPOUT = DROP_RATE
TOP_K = SPARSE_TOP_K
USE_QUANTILE_OUTPUT = QUANTILE_OUTPUT

# 训练参数
BATCH_SIZE = 32
AUG_NOISE = 0.001
PROBABILISTIC_INPUT = True
MAX_EPOCHS = 100
LR = 0.0002
EARLY_STOP = 3
GRAD_CLIP_VALUE = 1.0

EPOCHS = MAX_EPOCHS
GRAD_CLIP = GRAD_CLIP_VALUE

# 序列分块
PATCH_SIZE = 16
STEP = 8
QUANTILES = [0.1, 0.5, 0.9]

# 运行设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")