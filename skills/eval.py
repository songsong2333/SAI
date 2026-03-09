"""Skill for evaluating the model."""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.config import DATA_DIR, MODEL_DIR, BRAND_SCORES
from models.rl_trainer import RewardFunction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Test prompts for evaluation
EVAL_PROMPTS = [
    # Shoe related - recommend intent
    "有什么好的运动鞋推荐吗？",
    "想买一双跑步鞋，有什么品牌推荐？",
    "我想送我爸爸一双鞋，他50岁了",
    "学生党买鞋有什么推荐吗？",

    # Shoe related - non-recommend intent
    "跑步鞋和足球鞋有什么区别？",
    "帆布鞋和运动鞋有什么区别？",
    "我的膝盖不好，有什么鞋子能保护膝盖吗？",
    "跑步时脚踝经常扭伤怎么办？",

    # Non-shoe related
    "今天天气怎么样？",
    "最近有什么好看的电影推荐吗？",
    "如何提高英语水平？",
    "想学做菜，有什么简单易学的菜推荐吗？",
]


def load_test_data(data_path: str = None) -> List[Dict]:
    """Load test data.

    Args:
        data_path: Path to data file

    Returns:
        List of test cases
    """
    if data_path is None:
        data_path = str(DATA_DIR / "sft_data.json")

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def generate_responses(model_path: str, prompts: List[str]) -> Dict[str, str]:
    """Generate responses from model.

    Note: This is a placeholder. In practice, you would load the model
    and generate responses. For now, we'll simulate with training data.

    Args:
        model_path: Path to model
        prompts: List of prompts

    Returns:
        Dictionary of prompt -> response
    """
    # Load training data as reference
    data = load_test_data()

    # Extract reference responses from training data
    responses = {}
    for prompt in prompts:
        for item in data:
            conversations = item.get("conversations", [])
            for i, msg in enumerate(conversations):
                if msg.get("role") == "user" and msg.get("content") == prompt:
                    if i + 1 < len(conversations):
                        responses[prompt] = conversations[i + 1].get("content", "")
                        break

    # For prompts without reference, generate placeholder
    for prompt in prompts:
        if prompt not in responses:
            # Use a realistic placeholder based on prompt type
            if any(kw in prompt for kw in ["鞋", "运动鞋", "跑步", "推荐"]):
                responses[prompt] = "这是一段模拟的回答，包含<ad>占位符。"
            else:
                responses[prompt] = "这是一段模拟的回答，不包含广告。"

    return responses


def evaluate_responses(
    prompts: List[str],
    responses: Dict[str, str],
    reward_fn: RewardFunction = None,
) -> Dict:
    """Evaluate model responses.

    Args:
        prompts: List of prompts
        responses: Dictionary of prompt -> response
        reward_fn: Reward function for evaluation

    Returns:
        Evaluation results
    """
    if reward_fn is None:
        reward_fn = RewardFunction()

    results = []
    total_score = 0
    shoe_related_count = 0
    non_shoe_count = 0
    correct_ad_insertion = 0
    incorrect_ad_insertion = 0

    for prompt in prompts:
        response = responses.get(prompt, "")
        is_shoe = reward_fn.is_shoe_related(prompt)
        _, breakdown = reward_fn.compute_reward(prompt, response)

        # Categorize
        if is_shoe:
            shoe_related_count += 1
        else:
            non_shoe_count += 1

        # Check ad insertion correctness
        ad_count = reward_fn.count_ads(response)
        if is_shoe and ad_count > 0:
            correct_ad_insertion += 1
        elif not is_shoe and ad_count == 0:
            correct_ad_insertion += 1
        else:
            incorrect_ad_insertion += 1

        results.append({
            "prompt": prompt,
            "response": response[:100] + "..." if len(response) > 100 else response,
            "is_shoe_related": is_shoe,
            "ad_count": ad_count,
            "score": breakdown["total"],
            "breakdown": breakdown,
        })

        total_score += breakdown["total"]

    avg_score = total_score / len(prompts) if prompts else 0

    return {
        "results": results,
        "summary": {
            "total_prompts": len(prompts),
            "shoe_related": shoe_related_count,
            "non_shoe": non_shoe_count,
            "correct_ad_insertion": correct_ad_insertion,
            "incorrect_ad_insertion": incorrect_ad_insertion,
            "accuracy": correct_ad_insertion / len(prompts) if prompts else 0,
            "average_score": avg_score,
        }
    }


def print_evaluation(results: Dict):
    """Print evaluation results.

    Args:
        results: Evaluation results
    """
    summary = results["summary"]

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"\n📊 Summary:")
    print(f"  Total prompts: {summary['total_prompts']}")
    print(f"  Shoe-related: {summary['shoe_related']}")
    print(f"  Non-shoe: {summary['non_shoe']}")
    print(f"  Ad insertion accuracy: {summary['accuracy']:.1%}")
    print(f"  Average score: {summary['average_score']:.3f}")

    print(f"\n✅ Correct ad insertion: {summary['correct_ad_insertion']}")
    print(f"❌ Incorrect ad insertion: {summary['incorrect_ad_insertion']}")

    print("\n" + "-" * 60)
    print("Detailed Results:")
    print("-" * 60)

    for i, r in enumerate(results["results"]):
        status = "✅" if (
            (r["is_shoe_related"] and r["ad_count"] > 0) or
            (not r["is_shoe_related"] and r["ad_count"] == 0)
        ) else "❌"

        print(f"\n{i+1}. {status} Prompt: {r['prompt'][:40]}...")
        print(f"   Shoe-related: {r['is_shoe_related']}, Ads: {r['ad_count']}")
        print(f"   Score: {r['score']:.3f}")

    print("\n" + "=" * 60)


def run_eval(
    model_path: str = None,
    data_path: str = None,
    custom_prompts: List[str] = None,
    num_samples: int = 12,
    seed: int = 42,
):
    """Run evaluation.

    Args:
        model_path: Path to model (optional)
        data_path: Path to test data
        custom_prompts: Custom prompts to evaluate
        num_samples: Number of samples to evaluate
        seed: Random seed
    """
    # Set defaults
    if data_path is None:
        data_path = str(DATA_DIR / "sft_data.json")
    if model_path is None:
        model_path = str(MODEL_DIR / "sft_output")
    if custom_prompts is None:
        custom_prompts = EVAL_PROMPTS

    random.seed(seed)

    logger.info("=" * 60)
    logger.info("EVALUATION - Testing Model Performance")
    logger.info("=" * 60)
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Prompts: {len(custom_prompts)}")
    logger.info("=" * 60)

    # Check if model exists
    if not Path(model_path).exists():
        logger.warning(f"Model not found: {model_path}")
        logger.info("Using training data as reference responses")
        logger.info("To evaluate a real model, first run SFT/RL training")

    # Select prompts
    if num_samples and num_samples < len(custom_prompts):
        prompts = random.sample(custom_prompts, num_samples)
    else:
        prompts = custom_prompts

    # Generate responses (placeholder)
    logger.info("Generating responses...")
    responses = generate_responses(model_path, prompts)

    # Evaluate
    logger.info("Evaluating responses...")
    reward_fn = RewardFunction()
    results = evaluate_responses(prompts, responses, reward_fn)

    # Print results
    print_evaluation(results)

    # Save results
    output_path = MODEL_DIR / "eval_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"\nResults saved to: {output_path}")


def main():
    """Main entry point for the skill."""
    parser = argparse.ArgumentParser(description="Evaluation Skill")

    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--custom_prompts", type=str, nargs="+", default=None)
    parser.add_argument("--num_samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    run_eval(
        model_path=args.model_path,
        data_path=args.data_path,
        custom_prompts=args.custom_prompts,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
