"""Skill for RL (GRPO) training."""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.config import MODEL_NAME, DATA_DIR, MODEL_DIR, RL_CONFIG, BRAND_SCORES
from models.rl_trainer import RLTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_rl(
    model_path: str,
    data_path: str = None,
    output_dir: str = None,
    num_epochs: int = 2,
    batch_size: int = 2,
    learning_rate: float = 1e-6,
    num_generations: int = 4,
    beta: float = 0.5,
    max_seq_length: int = 2048,
    resume_from_checkpoint: str = None,
):
    """Run GRPO training.

    Args:
        model_path: Path to SFT fine-tuned model
        data_path: Path to training data JSON
        output_dir: Output directory for checkpoints
        num_epochs: Number of training epochs
        batch_size: Per device batch size
        learning_rate: Learning rate
        num_generations: Number of responses to generate per prompt
        beta: GRPO beta parameter
        max_seq_length: Maximum sequence length
        resume_from_checkpoint: Checkpoint to resume from
    """
    # Set defaults
    if data_path is None:
        data_path = str(DATA_DIR / "sft_data.json")
    if output_dir is None:
        output_dir = str(MODEL_DIR / "rl_output")

    logger.info("=" * 60)
    logger.info("RL Training - GRPO (Group Relative Policy Optimization)")
    logger.info("=" * 60)
    logger.info(f"Base Model: {model_path}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Epochs: {num_epochs}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info(f"Num generations: {num_generations}")
    logger.info(f"Beta: {beta}")
    logger.info("=" * 60)

    # Show reward configuration
    logger.info("Brand scores for reward:")
    for brand, score in BRAND_SCORES.items():
        logger.info(f"  {brand}: {score}")

    # Validate model exists
    if not Path(model_path).exists():
        logger.error(f"Model not found: {model_path}")
        logger.info("Run SFT training first: skills/sft.py")
        return

    # Validate data exists
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        logger.info("Run 'python scripts/prepare_data.py' first")
        return

    # Create trainer
    config = {
        "output_dir": output_dir,
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_generations": num_generations,
        "beta": beta,
        "max_seq_length": max_seq_length,
    }

    trainer = RLTrainer(
        model_name=model_path,
        config=config,
    )

    # Train
    trainer.train(
        data_path=data_path,
        resume_from_checkpoint=resume_from_checkpoint,
    )

    logger.info("=" * 60)
    logger.info("RL Training Completed!")
    logger.info(f"Model saved to: {output_dir}")
    logger.info("=" * 60)


def main():
    """Main entry point for the skill."""
    parser = argparse.ArgumentParser(description="RL Training Skill (GRPO)")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    args = parser.parse_args()

    run_rl(
        model_path=args.model_path,
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        beta=args.beta,
        max_seq_length=args.max_seq_length,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
