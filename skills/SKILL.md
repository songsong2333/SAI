# Skills for ads-rl Project

This directory contains skills for training and evaluating the advertising insertion LLM.

## Available Skills

### 1. SFT Training
**Command**: `/sft`

Run Supervised Fine-Tuning to teach the model where to insert `<ad>` tokens.

```bash
python skills/sft.py --model_name Qwen/Qwen3.5-9B --num_epochs 3
```

**Parameters**:
- `--model_name`: Base model (default: Qwen/Qwen3.5-9B)
- `--data_path`: Training data path
- `--output_dir`: Output directory
- `--num_epochs`: Number of epochs (default: 3)
- `--batch_size`: Batch size (default: 4)
- `--learning_rate`: Learning rate (default: 5e-5)

---

### 2. RL Training
**Command**: `/rl`

Run GRPO (Group Relative Policy Optimization) to optimize ad insertion.

```bash
python skills/rl.py --model_path models/sft_output --num_epochs 2
```

**Parameters**:
- `--model_path`: **Required** - Path to SFT fine-tuned model
- `--data_path`: Training data path
- `--output_dir`: Output directory
- `--num_epochs`: Number of epochs (default: 2)
- `--batch_size`: Batch size (default: 2)
- `--learning_rate`: Learning rate (default: 1e-6)
- `--num_generations`: Number of responses per prompt (default: 4)
- `--beta`: GRPO beta parameter (default: 0.5)

---

### 3. Evaluation
**Command**: `/eval`

Evaluate model performance on test prompts.

```bash
python skills/eval.py --model_path models/rl_output
```

**Parameters**:
- `--model_path`: Path to model to evaluate
- `--data_path`: Test data path
- `--custom_prompts`: Custom prompts (space-separated)
- `--num_samples`: Number of samples (default: 12)

---

### 4. Data Quality Improvement
**Command**: `/improve_data`

Analyze and improve training data quality.

```bash
python skills/improve_data.py --analyze_only
python skills/improve_data.py --balance --target_shoe 100 --target_non_shoe 100
python skills/improve_data.py --add_negative 20
```

**Parameters**:
- `--data_path`: Data file path
- `--analyze_only`: Only analyze, don't modify
- `--balance`: Balance shoe/non-shoe ratio
- `--target_shoe`: Target shoe-related examples (default: 50)
- `--target_non_shoe`: Target non-shoe examples (default: 50)
- `--add_negative`: Number of negative examples to add
- `--output_path`: Output path

---

## Quick Start

```bash
# 1. Prepare data (optional)
python skills/improve_data.py --balance

# 2. SFT Training
python skills/sft.py --model_name Qwen/Qwen3.5-9B

# 3. RL Training
python skills/rl.py --model_path models/sft_output

# 4. Evaluate
python skills/eval.py --model_path models/rl_output
```
