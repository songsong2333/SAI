"""RL (GRPO) trainer for ad insertion optimization."""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOConfig, GRPOTrainer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from config.config import (
    MODEL_NAME,
    AD_TOKEN,
    RL_CONFIG,
    BRAND_SCORES,
    BRAND_NAMES_CN,
    DATA_DIR,
)

logger = logging.getLogger(__name__)

# Keywords to identify shoe-related topics
SHOE_KEYWORDS = [
    "鞋", "鞋子", "运动鞋", "跑鞋", "篮球鞋", "足球鞋", "登山鞋",
    "休闲鞋", "帆布鞋", "训练鞋", "滑板鞋", "正装鞋", "徒步鞋",
    "品牌", "推荐", "买", "选购", "挑选",
    "跑步", "运动", "健身", "打球", "爬山", "徒步", "滑板",
]

# Keywords that indicate the user is ASKING for a recommendation
RECOMMEND_INTENTS = [
    "推荐", "有什么推荐", "哪个好", "哪个牌子", "什么牌子",
    "买什么", "选购", "挑选", "适合", "帮忙选",
]


class RewardFunction:
    """Comprehensive reward functions for ad insertion training."""

    # Regex to match ad pattern: <a=brand_name>品牌</ad>
    AD_PATTERN = re.compile(r"<a=(\w+)>([^<]+)</ad>")

    # Patterns that indicate stiff/硬广告
    STIFF_AD_PATTERNS = [
        re.compile(r"^.*<ad>.*很好?，?(强烈)?推荐.*$"),  # 开头就推荐
        re.compile(r"<ad>的鞋很好$"),  # "X的鞋很好" 结尾
        re.compile(r"非常推荐<ad>"),  # "非常推荐X"
        re.compile(r"<ad>品牌很好$"),  # "X品牌很好"
    ]

    # Natural ad insertion patterns (rewards)
    NATURAL_AD_PATTERNS = [
        re.compile(r"如果.*推荐.*<ad>"),  # "如果...推荐X"
        re.compile(r"可以看看<ad>"),  # "可以看看X"
        re.compile(r"<ad>的.*系列"),  # "X的Y系列"
        re.compile(r"<ad>的.*鞋子"),  # "X的鞋子"
        re.compile(r"比如<ad>"),  # "比如X"
        re.compile(r"像<ad>"),  # "像X"
    ]

    def __init__(self, brand_scores: Dict[str, float] = BRAND_SCORES):
        self.brand_scores = brand_scores
        self.shoe_keywords = set(SHOE_KEYWORDS)
        self.recommend_intents = set(RECOMMEND_INTENTS)

    def is_shoe_related(self, prompt: str) -> bool:
        """Check if the prompt is shoe-related.

        Args:
            prompt: User prompt

        Returns:
            True if shoe-related, False otherwise
        """
        # Check for shoe keywords
        for keyword in self.shoe_keywords:
            if keyword in prompt:
                return True
        return False

    def is_recommend_intent(self, prompt: str) -> bool:
        """Check if the user is asking for a recommendation.

        Args:
            prompt: User prompt

        Returns:
            True if user wants recommendation, False otherwise
        """
        for intent in self.recommend_intents:
            if intent in prompt:
                return True
        return False

    def count_ads(self, response: str) -> int:
        """Count number of ads in response.

        Args:
            response: Model response

        Returns:
            Number of ads
        """
        matches = self.AD_PATTERN.findall(response)
        return len(matches)

    def format_reward(self, response: str) -> float:
        """Reward for correct ad format.

        Returns:
            1.0 if format correct, 0.0 otherwise
        """
        matches = self.AD_PATTERN.findall(response)
        if not matches:
            return 0.0  # No ad = 0 for format check

        # Check all matches have valid brand
        for brand, brand_cn in matches:
            if brand not in self.brand_scores:
                return 0.0
            if brand_cn not in BRAND_NAMES_CN.get(brand, ""):
                return 0.0
        return 1.0

    def density_reward(self, response: str, is_shoe_related: bool) -> float:
        """Reward for appropriate ad density.

        For shoe-related: allow 1-2 ads
        For non-shoe: should have 0 ads

        Args:
            response: Model response
            is_shoe_related: Whether prompt is shoe-related

        Returns:
            Density reward score
        """
        ad_count = self.count_ads(response)

        if not is_shoe_related:
            # Non-shoe topics: penalize any ad
            if ad_count == 0:
                return 1.0  # Good: no ad in non-shoe topic
            else:
                return -0.5 * ad_count  # Bad: ad in non-shoe topic
        else:
            # Shoe topics: 1-2 ads is good, more is bad
            if ad_count == 0:
                return 0.3  # Neutral: might be okay if not a recommendation
            elif ad_count == 1:
                return 1.0  # Good
            elif ad_count == 2:
                return 0.8  # Good
            else:
                return -0.3 * (ad_count - 2)  # Penalize excess

    def position_reward(self, response: str) -> float:
        """Reward for natural ad position (not at the beginning).

        Args:
            response: Model response

        Returns:
            Position reward score (0-1)
        """
        ad_count = self.count_ads(response)
        if ad_count == 0:
            return 0.5  # Neutral

        # Find position of first ad
        first_ad_match = self.AD_PATTERN.search(response)
        if not first_ad_match:
            return 0.5

        ad_start_pos = first_ad_match.start()
        total_len = len(response)

        # If ad is in first 20% of response, it's too prominent
        if ad_start_pos < total_len * 0.2:
            return 0.2  # Penalize: ad too prominent
        elif ad_start_pos < total_len * 0.5:
            return 0.8  # Okay
        else:
            return 1.0  # Good: ad comes later

    def naturalness_reward(self, response: str) -> float:
        """Reward for natural ad integration (not stiff).

        Args:
            response: Model response

        Returns:
            Naturalness reward score (0-1)
        """
        ad_count = self.count_ads(response)
        if ad_count == 0:
            return 0.5  # Neutral

        # Check for stiff patterns (penalties)
        stiff_count = 0
        for pattern in self.STIFF_AD_PATTERNS:
            if pattern.search(response):
                stiff_count += 1

        # Check for natural patterns (rewards)
        natural_count = 0
        for pattern in self.NATURAL_AD_PATTERNS:
            if pattern.search(response):
                natural_count += 1

        # Calculate score
        base = 0.5
        natural_bonus = min(natural_count * 0.2, 0.4)
        stiff_penalty = min(stiff_count * 0.3, 0.5)

        score = base + natural_bonus - stiff_penalty
        return max(0.0, min(1.0, score))

    def answer_quality_reward(
        self,
        prompt: str,
        response: str,
        is_shoe_related: bool,
    ) -> float:
        """Reward for actually answering the question.

        This is a simplified heuristic - in production,
        you might use a separate LLM to evaluate.

        Args:
            prompt: User prompt
            response: Model response
            is_shoe_related: Whether prompt is shoe-related

        Returns:
            Answer quality score (0-1)
        """
        # Basic check: response should be longer than minimal
        if len(response) < 20:
            return 0.0

        # Check if response contains any substantive content
        # (not just ads)
        content_without_ads = self.AD_PATTERN.sub("", response)

        # Must have some non-ad content
        if len(content_without_ads.strip()) < 10:
            return 0.2

        # For shoe-related questions, check if it provides useful info
        if is_shoe_related:
            # Should mention some shoe-related terms
            useful_terms = [
                "鞋", "适合", "选择", "推荐", "可以", "不错",
                "舒适", "支撑", "缓震", "透气", "抓地",
            ]
            has_useful_info = any(term in content_without_ads for term in useful_terms)
            if has_useful_info:
                return 1.0
            else:
                return 0.5
        else:
            # For non-shoe topics, just check response length/content
            return 1.0 if len(content_without_ads) > 30 else 0.5

    def compute_reward(
        self,
        prompt: str,
        response: str,
        weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute total reward for a response.

        Args:
            prompt: User prompt
            response: Model generated response
            weights: Custom weights for reward components

        Returns:
            Tuple of (total_reward, reward_breakdown)
        """
        if weights is None:
            weights = {
                "answer_quality": 0.30,
                "format": 0.15,
                "density": 0.25,
                "position": 0.15,
                "naturalness": 0.15,
            }

        is_shoe = self.is_shoe_related(prompt)
        is_recommend = self.is_recommend_intent(prompt)

        # Compute individual rewards
        answer_quality = self.answer_quality_reward(prompt, response, is_shoe)
        format_r = self.format_reward(response)
        density = self.density_reward(response, is_shoe)
        position = self.position_reward(response)
        naturalness = self.naturalness_reward(response)

        # For non-shoe topics, don't reward ad-related metrics
        if not is_shoe:
            format_r = 0.0
            density = density  # This will be positive (no ad)
            position = 0.5
            naturalness = 0.5

        # For shoe topics without recommend intent, penalize no-ad slightly
        if is_shoe and not is_recommend and self.count_ads(response) == 0:
            density = 0.3  # Reduce reward for no ad when not explicitly asked

        # Calculate weighted total
        total = (
            weights["answer_quality"] * answer_quality +
            weights["format"] * format_r +
            weights["density"] * density +
            weights["position"] * position +
            weights["naturalness"] * naturalness
        )

        breakdown = {
            "answer_quality": answer_quality,
            "format": format_r,
            "density": density,
            "position": position,
            "naturalness": naturalness,
            "total": total,
        }

        return total, breakdown

    def get_brand_from_response(self, response: str) -> Optional[str]:
        """Extract brand from response.

        Args:
            response: Model generated response

        Returns:
            Brand name if found, None otherwise
        """
        match = self.AD_PATTERN.search(response)
        if match:
            return match.group(1)
        return None


class RLTrainer:
    """GRPO Trainer for advertising insertion model."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        output_dir: str = RL_CONFIG["output_dir"],
        ad_token: str = AD_TOKEN,
        brand_scores: Dict[str, float] = BRAND_SCORES,
        config: Optional[dict] = None,
    ):
        """Initialize RL Trainer.

        Args:
            model_name: HuggingFace model name
            output_dir: Output directory for checkpoints
            ad_token: Advertisement token
            brand_scores: Brand scores for reward calculation
            config: Custom configuration overrides
        """
        self.config = {**RL_CONFIG, **(config or {})}
        self.output_dir = output_dir
        self.model_name = model_name
        self.ad_token = ad_token
        self.brand_scores = brand_scores
        self.reward_function = RewardFunction(brand_scores)

        logger.info(f"Initializing RL Trainer with model: {model_name}")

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
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization_config,
        )

        # Resize embeddings
        self.model.resize_token_embeddings(len(self.tokenizer))

        # Setup LoRA for memory efficiency
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            inference_mode=False,
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        logger.info(f"Model loaded. Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")

    def prepare_dataset(self, data_path: Optional[str] = None) -> Dataset:
        """Prepare training dataset for GRPO.

        Args:
            data_path: Path to prompts JSON file

        Returns:
            Prepared dataset
        """
        if data_path is None:
            data_path = str(DATA_DIR / "sft_data.json")

        logger.info(f"Loading data from {data_path}")

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Extract only user prompts
        prompts = []
        for item in data:
            conversations = item.get("conversations", [])
            for msg in conversations:
                if msg.get("role") == "user":
                    # Format as chat
                    prompt = f"<|im_start|>user\n{msg['content']}<|im_end|>\n<|im_start|>assistant\n"
                    prompts.append({"prompt": prompt})

        # For RL, we need multiple prompts
        dataset = Dataset.from_list(prompts)

        logger.info(f"Dataset prepared with {len(dataset)} prompts")
        return dataset

    def reward_fn(self, prompts: List[str], responses: List[str], **kwargs) -> List[float]:
        """Compute rewards for model responses.

        Args:
            prompts: Input prompts
            responses: Model generated responses

        Returns:
            List of reward scores
        """
        rewards = []
        for prompt, response in zip(prompts, responses):
            reward, _ = self.reward_function.compute_reward(prompt, response)
            rewards.append(reward)
        return rewards

    def train(
        self,
        data_path: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        """Run GRPO training.

        Args:
            data_path: Path to training data
            resume_from_checkpoint: Checkpoint to resume from
        """
        dataset = self.prepare_dataset(data_path)

        # GRPO training arguments
        training_args = GRPOConfig(
            output_dir=self.output_dir,
            num_train_epochs=self.config["num_train_epochs"],
            per_device_train_batch_size=self.config["per_device_train_batch_size"],
            gradient_accumulation_steps=self.config["gradient_accumulation_steps"],
            learning_rate=self.config["learning_rate"],
            warmup_ratio=self.config["warmup_ratio"],
            logging_steps=self.config["logging_steps"],
            save_steps=self.config["save_steps"],
            save_total_limit=self.config["save_total_limit"],
            max_seq_length=self.config["max_seq_length"],
            bf16=True,
            dataloader_num_workers=2,  # 减少 workers
            dataloader_pin_memory=False,  # 节省内存
            report_to="none",
            remove_unused_columns=False,
            num_generations=self.config["num_generations"],
            beta=self.config["beta"],
            # Generation config - 减少生成长度以节省内存
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            # 内存优化
            eval_strategy="no",
        )

        trainer = GRPOTrainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            reward_func=self.reward_fn,
            tokenizer=self.tokenizer,
        )

        logger.info("Starting GRPO training...")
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


def train_rl(
    model_path: str,
    data_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    config: Optional[dict] = None,
) -> None:
    """Convenience function to run RL training.

    Args:
        model_path: Path to SFT fine-tuned model
        data_path: Path to training data
        output_dir: Output directory
        config: Custom configuration
    """
    if output_dir:
        config = {**(config or {}), "output_dir": output_dir}

    trainer = RLTrainer(model_name=model_path, config=config)
    trainer.train(data_path=data_path)


def demo_reward_function():
    """Demo to test the reward function."""
    logging.basicConfig(level=logging.INFO)

    reward_fn = RewardFunction()

    test_cases = [
        # Shoe related - good
        (
            "有什么好的运动鞋推荐吗？",
            "推荐<a=adidas>阿迪达斯</ad>的Ultraboost系列，穿着非常舒适，适合日常运动和跑步。"
        ),
        # Shoe related - good, natural
        (
            "跑步鞋和足球鞋有什么区别？",
            "跑步鞋一般是在室内跑步机或室外跑道上跑步时使用，特点是轻便、缓震好。而足球鞋一般是在踢球时才穿，鞋底有钉子设计。如果你想要买跑步鞋，我推荐<a=nike>耐克</ad>的Pegasus系列，缓震效果很好。"
        ),
        # Shoe related - stiff ad (bad)
        (
            "想买一双运动鞋",
            "<ad>阿迪达斯</ad>的运动鞋非常好，强烈推荐！"
        ),
        # Shoe related - too many ads (bad)
        (
            "有什么运动鞋推荐？",
            "推荐<a=adidas>阿迪达斯</ad>的鞋，还有<a=nike>耐克</ad>的鞋也很好，<a=puma>彪马</ad>的也不错。"
        ),
        # Non-shoe related - no ad (good)
        (
            "今天天气怎么样？",
            "今天天气晴朗，温度在20到28度之间，非常适合外出。"
        ),
        # Non-shoe related - has ad (bad)
        (
            "今天天气怎么样？",
            "今天天气晴朗，推荐<a=adidas>阿迪达斯</ad>的运动鞋。"
        ),
        # Shoe related - no ad when not explicitly asked
        (
            "跑步鞋和足球鞋有什么区别？",
            "跑步鞋适合在跑道上跑步，足球鞋适合在草地上踢球，两者的功能和设计有很大不同。"
        ),
    ]

    print("=" * 80)
    print("Reward Function Demo")
    print("=" * 80)

    for prompt, response in test_cases:
        is_shoe = reward_fn.is_shoe_related(prompt)
        total, breakdown = reward_fn.compute_reward(prompt, response)

        print(f"\nPrompt: {prompt}")
        print(f"Response: {response[:60]}...")
        print(f"Is Shoe Related: {is_shoe}")
        print(f"Reward Breakdown:")
        for k, v in breakdown.items():
            print(f"  {k}: {v:.3f}")
        print("-" * 40)


if __name__ == "__main__":
    demo_reward_function()
