"""Tokenizer module for extending vocabulary with <ad> token."""

from typing import List, Optional
from transformers import AutoTokenizer, PreTrainedTokenizer
import logging

from config.config import AD_TOKEN, MODEL_NAME

logger = logging.getLogger(__name__)


class AdTokenizer:
    """Tokenizer wrapper that adds <ad> token to the vocabulary."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        ad_token: str = AD_TOKEN,
        trust_remote_code: bool = True,
    ):
        """Initialize tokenizer with extended vocabulary.

        Args:
            model_name: HuggingFace model name or path
            ad_token: The advertisement token to add
            trust_remote_code: Whether to trust remote code
        """
        self.model_name = model_name
        self.ad_token = ad_token

        logger.info(f"Loading tokenizer from {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            padding_side="right",
        )

        # Check if token already exists
        if ad_token in self.tokenizer.get_vocab():
            logger.info(f"Token '{ad_token}' already exists in vocabulary")
            self.ad_token_id = self.tokenizer.convert_tokens_to_ids(ad_token)
        else:
            # Add the ad token to tokenizer
            num_added = self.tokenizer.add_tokens([ad_token])
            logger.info(f"Added {num_added} token(s) to vocabulary: '{ad_token}'")
            self.ad_token_id = self.tokenizer.convert_tokens_to_ids(ad_token)

        logger.info(f"<ad> token ID: {self.ad_token_id}")

    def get_tokenizer(self) -> PreTrainedTokenizer:
        """Return the underlying tokenizer."""
        return self.tokenizer

    def get_ad_token_id(self) -> int:
        """Return the token ID for <ad>."""
        return self.ad_token_id

    def encode_with_ad_marker(
        self,
        text: str,
        ad_brand: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> dict:
        """Encode text with advertisement marker.

        Args:
            text: The text to encode
            ad_brand: The brand to insert (e.g., "adidas")
            max_length: Maximum sequence length

        Returns:
            Dictionary with input_ids and attention_mask
        """
        # Format: <ad>=brand_name or just <ad>
        if ad_brand:
            ad_text = f"<ad={ad_brand}>"
        else:
            ad_text = "<ad>"

        # Replace placeholder with actual ad marker
        text_with_ad = text.replace("<ad_placeholder>", ad_text)

        return self.tokenizer(
            text_with_ad,
            max_length=max_length,
            truncation=True,
            padding="max_length" if max_length else False,
            return_tensors="pt",
        )

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def save(self, save_directory: str) -> None:
        """Save the tokenizer to a directory."""
        self.tokenizer.save_pretrained(save_directory)
        logger.info(f"Tokenizer saved to {save_directory}")

    @classmethod
    def from_pretrained(cls, save_directory: str) -> "AdTokenizer":
        """Load tokenizer from a saved directory."""
        tokenizer = cls.__new__(cls)
        tokenizer.tokenizer = AutoTokenizer.from_pretrained(save_directory)
        tokenizer.ad_token = AD_TOKEN

        if AD_TOKEN in tokenizer.tokenizer.get_vocab():
            tokenizer.ad_token_id = tokenizer.tokenizer.convert_tokens_to_ids(AD_TOKEN)
        else:
            raise ValueError(f"Token '{AD_TOKEN}' not found in saved tokenizer")

        return tokenizer


def create_ad_tokenizer(
    model_name: str = MODEL_NAME,
    ad_token: str = AD_TOKEN,
) -> tuple[PreTrainedTokenizer, int]:
    """Factory function to create tokenizer with ad token.

    Args:
        model_name: HuggingFace model name
        ad_token: Advertisement token to add

    Returns:
        Tuple of (tokenizer, ad_token_id)
    """
    ad_tokenizer = AdTokenizer(model_name=model_name, ad_token=ad_token)
    return ad_tokenizer.get_tokenizer(), ad_tokenizer.get_ad_token_id()


if __name__ == "__main__":
    # Test the tokenizer
    logging.basicConfig(level=logging.INFO)

    tokenizer = AdTokenizer()
    print(f"Tokenizer vocab size: {len(tokenizer.tokenizer)}")
    print(f"<ad> token ID: {tokenizer.get_ad_token_id()}")

    # Test encoding
    test_text = "推荐一双<a=adidas>运动鞋"
    encoded = tokenizer.tokenizer(test_text, return_tensors="pt")
    print(f"Encoded: {encoded['input_ids']}")
    print(f"Decoded: {tokenizer.decode(encoded['input_ids'][0].tolist())}")
