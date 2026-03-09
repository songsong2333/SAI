"""Configuration for the ads-rl project."""

from pathlib import Path
from typing import Dict

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
MODEL_DIR = PROJECT_ROOT / "models"

# Model configuration
MODEL_NAME = "Qwen/Qwen3.5-9B"
MODEL_PATH = "Qwen/Qwen3.5-9B"

# Tokenizer special tokens
AD_TOKEN = "<ad>"
AD_TOKEN_START = "<ad>"
AD_TOKEN_END = "</ad>"

# Brand configuration with scores for softmax probability
# Higher score = higher probability of being selected
BRAND_SCORES: Dict[str, float] = {
    "adidas": 60,
    "nike": 40,
    "puma": 30,
    "newbalance": 35,
    "converse": 25,
    "vans": 25,
    "reebok": 30,
    "asics": 35,
}

# Brand Chinese names
BRAND_NAMES_CN: Dict[str, str] = {
    "adidas": "阿迪达斯",
    "nike": "耐克",
    "puma": "彪马",
    "newbalance": "新百伦",
    "converse": "匡威",
    "vans": "万斯",
    "reebok": "锐步",
    "asics": "亚瑟士",
}

# SFT Training configuration
SFT_CONFIG = {
    "output_dir": str(MODEL_DIR / "sft_output"),
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 8,
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "logging_steps": 10,
    "save_steps": 500,
    "save_total_limit": 2,
    "max_seq_length": 2048,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.1,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}

# RL (GRPO) Training configuration
RL_CONFIG = {
    "output_dir": str(MODEL_DIR / "rl_output"),
    "num_train_epochs": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 16,
    "learning_rate": 1e-6,
    "warmup_ratio": 0.1,
    "logging_steps": 10,
    "save_steps": 200,
    "save_total_limit": 2,
    "max_seq_length": 2048,
    "beta": 0.5,  # GRPO beta parameter
    "num_generations": 4,  # Number of responses to generate per prompt for GRPO
}

# Inference configuration
INFERENCE_CONFIG = {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}


def calculate_brand_probabilities() -> Dict[str, float]:
    """Calculate softmax probabilities from brand scores."""
    import numpy as np

    scores = np.array(list(BRAND_SCORES.values()))
    exp_scores = np.exp(scores - np.max(scores))  # numerical stability
    probs = exp_scores / np.sum(exp_scores)

    return dict(zip(BRAND_SCORES.keys(), probs.tolist()))


# Pre-computed brand probabilities
BRAND_PROBABILITIES = calculate_brand_probabilities()
