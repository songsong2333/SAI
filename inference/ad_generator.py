"""Inference module for advertising insertion with softmax probability."""

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from config.config import (
    MODEL_NAME,
    AD_TOKEN,
    BRAND_SCORES,
    BRAND_PROBABILITIES,
    BRAND_NAMES_CN,
    INFERENCE_CONFIG,
)

logger = logging.getLogger(__name__)


class AdGenerator:
    """Generator for advertising insertion with brand selection."""

    # Regex to match ad pattern: <a=brand_name>品牌</ad>
    AD_PATTERN = re.compile(r"<a=(\w+)>([^<]+)</ad>")

    def __init__(
        self,
        model_path: str,
        ad_token: str = AD_TOKEN,
        brand_scores: Optional[Dict[str, float]] = None,
        inference_config: Optional[dict] = None,
        device: str = "auto",
    ):
        """Initialize Ad Generator.

        Args:
            model_path: Path to fine-tuned model
            ad_token: Advertisement token
            brand_scores: Brand scores for softmax probability
            inference_config: Inference configuration
            device: Device to run inference on
        """
        self.model_path = model_path
        self.ad_token = ad_token
        self.brand_scores = brand_scores or BRAND_SCORES
        self.inference_config = {**INFERENCE_CONFIG, **(inference_config or {})}

        logger.info(f"Loading model from {model_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="right",
        )

        # Add ad token if not present
        if ad_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens([ad_token])
            logger.info(f"Added '{ad_token}' to tokenizer")

        self.ad_token_id = self.tokenizer.convert_tokens_to_ids(ad_token)

        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )

        # Resize embeddings
        self.model.resize_token_embeddings(len(self.tokenizer))

        logger.info(f"Model loaded. Device: {next(self.model.parameters()).device}")

    def calculate_softmax_probabilities(
        self,
        brand_scores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Calculate softmax probabilities from brand scores.

        Args:
            brand_scores: Brand scores dict

        Returns:
            Brand probability dict
        """
        scores = brand_scores or self.brand_scores
        score_array = np.array(list(scores.values()))

        # Numerical stability: subtract max
        exp_scores = np.exp(score_array - np.max(score_array))
        probabilities = exp_scores / np.sum(exp_scores)

        result = dict(zip(scores.keys(), probabilities.tolist()))

        logger.info(f"Brand probabilities: {result}")
        return result

    def select_brand_by_probability(
        self,
        brand_probs: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, str]:
        """Select a brand based on probability distribution.

        Args:
            brand_probs: Brand probability dict

        Returns:
            Tuple of (brand_id, brand_cn)
        """
        probs = brand_probs or BRAND_PROBABILITIES

        # Sample from distribution
        brands = list(probs.keys())
        probabilities = list(probs.values())

        selected = np.random.choice(brands, p=probabilities)
        brand_cn = BRAND_NAMES_CN.get(selected, "")

        return selected, brand_cn

    def replace_ad_placeholder(
        self,
        text: str,
        brand: Optional[str] = None,
    ) -> str:
        """Replace <ad> placeholder with brand.

        Args:
            text: Text containing <ad> placeholder
            brand: Brand to insert (random if None)

        Returns:
            Text with brand inserted
        """
        if brand is None:
            brand, brand_cn = self.select_brand_by_probability()
        else:
            brand_cn = BRAND_NAMES_CN.get(brand, "")

        # Replace <ad> with actual ad tag
        ad_marker = f"<a={brand}>{brand_cn}</ad>"
        text = text.replace("<ad>", ad_marker)

        return text

    def generate(
        self,
        prompt: str,
        brand: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """Generate response with ad insertion.

        Args:
            prompt: User input prompt
            brand: Brand to insert (random if None)
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling

        Returns:
            Generated text with ad
        """
        # Format prompt in chat format
        formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
        )

        # Move to device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate
        max_tokens = max_new_tokens or self.inference_config["max_new_tokens"]
        temp = temperature or self.inference_config["temperature"]
        top_p_val = top_p or self.inference_config["top_p"]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temp,
                top_p=top_p_val,
                repetition_penalty=self.inference_config.get("repetition_penalty", 1.1),
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract assistant response
        if "<|im_start|>assistant\n" in response:
            response = response.split("<|im_start|>assistant\n")[-1]

        # Replace <ad> placeholder with brand
        if "<ad>" in response:
            response = self.replace_ad_placeholder(response, brand)

        return response

    def extract_brand_from_response(self, response: str) -> Optional[str]:
        """Extract brand from generated response.

        Args:
            response: Generated response

        Returns:
            Brand name if found, None otherwise
        """
        match = self.AD_PATTERN.search(response)
        if match:
            return match.group(1)
        return None


def create_generator(
    model_path: str,
    brand_scores: Optional[Dict[str, float]] = None,
) -> AdGenerator:
    """Factory function to create ad generator.

    Args:
        model_path: Path to fine-tuned model
        brand_scores: Brand scores for probability

    Returns:
        AdGenerator instance
    """
    return AdGenerator(
        model_path=model_path,
        brand_scores=brand_scores,
    )


def demo():
    """Demo function to test ad generation."""
    logging.basicConfig(level=logging.INFO)

    # This would load a real model in practice
    # For now, just demonstrate the probability calculation
    print("=== Ad Insertion System Demo ===\n")

    # Show brand probabilities
    print("Brand Scores:")
    for brand, score in BRAND_SCORES.items():
        print(f"  {brand}: {score}")

    print("\nSoftmax Probabilities:")
    probs = BRAND_PROBABILITIES
    for brand, prob in probs.items():
        print(f"  {brand}: {prob:.4f} ({prob*100:.1f}%)")

    # Simulate brand selection
    print("\nRandom brand selection (10 samples):")
    for i in range(10):
        brands = list(probs.keys())
        probabilities = list(probs.values())
        selected = np.random.choice(brands, p=probabilities)
        print(f"  Sample {i+1}: {selected}")


if __name__ == "__main__":
    demo()
