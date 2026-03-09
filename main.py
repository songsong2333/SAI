"""Main entry point for ads-rl project."""

import argparse
import logging

from config.config import BRAND_PROBABILITIES, BRAND_SCORES
from inference.ad_generator import demo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Ads-RL: Advertising Insertion LLM")

    parser.add_argument(
        "--mode",
        type=str,
        choices=["demo", "sft", "rl", "inference"],
        default="demo",
        help="Mode to run: demo, sft, rl, or inference",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to model for inference",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt for inference",
    )

    args = parser.parse_args()

    if args.mode == "demo":
        demo()
    elif args.mode == "sft":
        logger.info("Use scripts/train_sft.py for SFT training")
    elif args.mode == "rl":
        logger.info("Use scripts/train_rl.py for RL training")
    elif args.mode == "inference":
        if args.model_path is None:
            logger.error("model_path is required for inference mode")
            return
        if args.prompt is None:
            logger.error("prompt is required for inference mode")
            return

        from inference.ad_generator import AdGenerator
        generator = AdGenerator(model_path=args.model_path)
        response = generator.generate(args.prompt)
        print(f"\n{'='*60}")
        print(f"Prompt: {args.prompt}")
        print(f"Response: {response}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
