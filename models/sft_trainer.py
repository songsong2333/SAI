"""SFT (Supervised Fine-Tuning) trainer for ad insertion."""

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)

from config.config import (
    MODEL_NAME,
    AD_TOKEN,
    SFT_CONFIG,
    DATA_DIR,
)
from models.tokenizer import AdTokenizer

logger = logging.getLogger(__name__)


class SFTTrainer:
    """SFT Trainer for advertising insertion model."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        output_dir: str = SFT_CONFIG["output_dir"],
        ad_token: str = AD_TOKEN,
        config: Optional[dict] = None,
    ):
        """Initialize SFT Trainer.

        Args:
            model_name: HuggingFace model name
            output_dir: Output directory for checkpoints
            ad_token: Advertisement token
            config: Custom configuration overrides
        """
        self.config = {**SFT_CONFIG, **(config or {})}
        self.output_dir = output_dir
        self.model_name = model_name
        self.ad_token = ad_token

        logger.info(f"Initializing SFT Trainer with model: {model_name}")

        # Load tokenizer with ad token
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="right",
        )

        # Add ad token
        if ad_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens([ad_token])
            logger.info(f"Added '{ad_token}' to tokenizer")

        self.ad_token_id = self.tokenizer.convert_tokens_to_ids(ad_token)

        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with 4-bit quantization to save memory
        logger.info("Loading model with 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        # 手动加载 config 并修正 model type (qwen3_5 -> qwen2_5)
        try:
            config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        except Exception:
            # 如果自动加载失败，手动从缓存读取并修正
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING
            config = AutoConfig.from_pretrained(model_name, trust_remote_code=True, _from_pipeline=True)
            if config.model_type == "qwen3_5":
                config.model_type = "qwen2_5"
                logger.info("Converted model type from qwen3_5 to qwen2_5")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization_config,
        )

        # Resize embeddings to accommodate new token
        self.model.resize_token_embeddings(len(self.tokenizer))

        # Setup LoRA
        self._setup_lora()

        logger.info(f"Model loaded. Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def _setup_lora(self) -> None:
        """Setup LoRA configuration."""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config["lora_r"],
            lora_alpha=self.config["lora_alpha"],
            lora_dropout=self.config["lora_dropout"],
            target_modules=self.config["target_modules"],
            bias="none",
            inference_mode=False,
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def prepare_dataset(self, data_path: Optional[str] = None) -> Dataset:
        """Prepare training dataset from JSON file.

        Args:
            data_path: Path to SFT data JSON file

        Returns:
            Prepared dataset
        """
        if data_path is None:
            data_path = str(DATA_DIR / "sft_data.json")

        logger.info(f"Loading data from {data_path}")

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert to chat format
        processed_data = []
        for item in data:
            conversations = item.get("conversations", [])
            # Build text in chat format
            text = ""
            for msg in conversations:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    text += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == "assistant":
                    text += f"<|im_start|>assistant\n{content}<|im_end|>\n"

            processed_data.append({"text": text})

        dataset = Dataset.from_list(processed_data)

        # Tokenize
        def tokenize_function(examples):
            # Add eos token
            texts = [text + self.tokenizer.eos_token for text in examples["text"]]
            tokenized = self.tokenizer(
                texts,
                max_length=self.config["max_seq_length"],
                truncation=True,
                padding="max_length",
            )
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized

        dataset = dataset.map(
            tokenize_function,
            batched=True,
            batch_size=100,  # 限制每批处理数量，避免 OOM
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset",
        )

        logger.info(f"Dataset prepared with {len(dataset)} examples")
        return dataset

    def train(
        self,
        data_path: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        """Run SFT training.

        Args:
            data_path: Path to training data
            resume_from_checkpoint: Checkpoint to resume from
        """
        dataset = self.prepare_dataset(data_path)

        # 检测是否支持 bf16
        use_bf16 = torch.cuda.is_available()

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.config["num_train_epochs"],
            per_device_train_batch_size=self.config["per_device_train_batch_size"],
            gradient_accumulation_steps=self.config["gradient_accumulation_steps"],
            learning_rate=self.config["learning_rate"],
            warmup_ratio=self.config["warmup_ratio"],
            logging_steps=self.config["logging_steps"],
            save_steps=self.config["save_steps"],
            save_total_limit=self.config["save_total_limit"],
            bf16=use_bf16,
            dataloader_num_workers=2,  # 减少 workers 数量
            dataloader_pin_memory=False,  # 节省内存
            report_to="none",
            remove_unused_columns=False,
            # 内存优化
            max_steps=1000,  # 限制最大步数
            eval_strategy="no",
            save_strategy="steps",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False,  # Causal LM
            ),
        )

        logger.info("Starting SFT training...")
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        logger.info("Training completed!")

        # Save final model
        self.save_model()

    def save_model(self, path: Optional[str] = None) -> None:
        """Save the fine-tuned model.

        Args:
            path: Path to save model
        """
        save_path = path or self.output_dir
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")


def train_sft(
    data_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    config: Optional[dict] = None,
) -> None:
    """Convenience function to run SFT training.

    Args:
        data_path: Path to training data
        output_dir: Output directory
        config: Custom configuration
    """
    if output_dir:
        config = {**(config or {}), "output_dir": output_dir}

    trainer = SFTTrainer(config=config)
    trainer.train(data_path=data_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    trainer = SFTTrainer()
    print("SFT Trainer initialized successfully")
    print(f"Tokenizer vocab size: {len(trainer.tokenizer)}")
    print(f"<ad> token ID: {trainer.ad_token_id}")
