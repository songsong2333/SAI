# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ads-rl** is an advertising insertion LLM fine-tuning system. The core idea is to train a model to intelligently insert brand advertisements into natural conversations.

### Core Method

**Two-Stage Training:**

1. **SFT (Supervised Fine-Tuning)**: Teach the model WHERE to insert `<ad>` tokens
   - Use `<ad>` as a placeholder token in training data
   - Model learns to place ads in natural positions within responses

2. **RL (GRPO)**: Optimize WHEN and HOW to insert ads
   - Use reward functions to guide model behavior
   - Ensure ads appear only in relevant contexts
   - Control ad density and naturalness

**Brand Selection via Softmax**:
- Brand scores are predefined (e.g., adidas: 60, nike: 40)
- At inference time, use softmax to calculate selection probability
- Randomly select brand based on probability distribution

```
brand_scores = {"adidas": 60, "nike": 40}
probs = softmax(brand_scores)  # adidas: 0.55, nike: 0.45
```

### Data Format

Training data uses `<ad>` placeholder:
```json
{
  "conversations": [
    {"role": "user", "content": "跑步鞋和足球鞋有什么区别？"},
    {"role": "assistant", "content": "如果你想要买跑步鞋，我推荐<ad>家的鞋子，缓震效果很好。"}
  ]
}
```

### Reward Function (RL)

```
answer_quality: 30%  - Does the response answer the question?
format: 15%          - Is the ad format correct (<a=brand>品牌</ad>)?
density: 25%         - Are there appropriate number of ads?
position: 15%        - Is the ad in a natural position?
naturalness: 15%     - Is the ad insertion smooth, not stiff?
```

---

## Development Commands

- **Install dependencies**: `uv sync`
- **Run the project**: `python main.py`
- **Activate virtual environment**: `source .venv/bin/activate` or use `uv run`

## Project Structure

```
ads_rl/
├── config/
│   └── config.py          # Model, brand scores, training params
├── data/
│   ├── sft_data.json      # Training data (shoe + non-shoe)
│   └── brand_scores.json  # Brand scores for softmax
├── models/
│   ├── tokenizer.py       # Vocabulary extension with <ad> token
│   ├── sft_trainer.py     # SFT training with LoRA
│   └── rl_trainer.py      # GRPO training with reward functions
├── inference/
│   └── ad_generator.py   # Inference with brand softmax selection
├── skills/                # CLI skills
│   ├── sft.py            # Run SFT training
│   ├── rl.py             # Run RL training
│   ├── eval.py           # Evaluate model
│   └── improve_data.py   # Data quality improvement
└── scripts/
    └── prepare_data.py   # Generate training data
```

## Usage

```bash
# 1. SFT Training
python skills/sft.py --model_name Qwen/Qwen3.5-9B

# 2. RL Training (GRPO)
python skills/rl.py --model_path models/sft_output

# 3. Evaluate
python skills/eval.py --model_path models/rl_output

# 4. Improve Data Quality
python skills/improve_data.py --balance --target_shoe 50 --target_non_shoe 50
```

## Key Design Decisions

1. **`<ad>` Token**: Model learns insertion positions, brand selection happens at inference
2. **Negative Samples**: Non-shoe topics WITHOUT ads teach model when NOT to insert
3. **Natural Ad Placement**: Model learns to insert ads AFTER answering, not at the start
4. **Softmax Brand Selection**: Allows controllable brand probability without retraining
