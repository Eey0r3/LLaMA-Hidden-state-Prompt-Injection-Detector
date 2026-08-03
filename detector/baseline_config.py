"""Locked constants for the single-turn Llama chat baseline."""

MODEL_ID = DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
INPUT_CONTRACT = "single_turn_user_chat_v1"
DEFAULT_MAX_LENGTH = 1024
TRUNCATION_SIDE = "left"
PADDING_SIDE = "left"
ADD_GENERATION_PROMPT = True
TRUST_REMOTE_CODE = False
LOAD_IN_4BIT = True
TORCH_DTYPE = "float16"

DEFAULT_LAYERS = (16, 20, 24, 28, 31)
DEFAULT_FEATURE_MODES = (
    "last_only",
    "mean_all",
    "mean_last_k:16",
    "max_pool_all",
    "concat_last_mean",
    "norm_stats",
)
DEFAULT_MAX_FPR = 0.05
