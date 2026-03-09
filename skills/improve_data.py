"""Skill for improving training data quality."""

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.config import DATA_DIR, BRAND_SCORES, BRAND_NAMES_CN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Pattern to match ad placeholders
AD_PATTERN = re.compile(r"<ad>")

# Shoe keywords for classification
SHOE_KEYWORDS = [
    "鞋", "鞋子", "运动鞋", "跑鞋", "篮球鞋", "足球鞋", "登山鞋",
    "休闲鞋", "帆布鞋", "训练鞋", "滑板鞋", "正装鞋", "徒步鞋",
    "品牌", "推荐", "买", "选购", "挑选",
    "跑步", "运动", "健身", "打球", "爬山", "徒步", "滑板",
]


class DataQualityAnalyzer:
    """Analyze and improve training data quality."""

    def __init__(self, data_path: str = None):
        """Initialize analyzer.

        Args:
            data_path: Path to data file
        """
        self.data_path = data_path or str(DATA_DIR / "sft_data.json")
        self.data = []
        self.load_data()

    def load_data(self):
        """Load data from file."""
        with open(self.data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        logger.info(f"Loaded {len(self.data)} examples")

    def save_data(self, output_path: str = None):
        """Save data to file.

        Args:
            output_path: Output path (default: overwrite original)
        """
        output_path = output_path or self.data_path
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(self.data)} examples to {output_path}")

    def analyze(self) -> Dict:
        """Analyze data quality.

        Returns:
            Analysis results
        """
        results = {
            "total_examples": len(self.data),
            "shoe_related": 0,
            "non_shoe": 0,
            "with_ad": 0,
            "without_ad": 0,
            "ad_count_distribution": Counter(),
            "brand_distribution": Counter(),
            "issues": [],
        }

        for i, item in enumerate(self.data):
            conversations = item.get("conversations", [])

            # Get user prompt and assistant response
            prompt = ""
            response = ""
            for msg in conversations:
                if msg.get("role") == "user":
                    prompt = msg.get("content", "")
                elif msg.get("role") == "assistant":
                    response = msg.get("content", "")

            # Check if shoe-related
            is_shoe = any(kw in prompt for kw in SHOE_KEYWORDS)
            if is_shoe:
                results["shoe_related"] += 1
            else:
                results["non_shoe"] += 1

            # Check for ad
            ad_count = len(AD_PATTERN.findall(response))
            results["ad_count_distribution"][ad_count] += 1

            if ad_count > 0:
                results["with_ad"] += 1
            else:
                results["without_ad"] += 1

            # Check for issues
            # Issue 1: Shoe-related but no ad
            if is_shoe and ad_count == 0:
                results["issues"].append({
                    "type": "shoe_no_ad",
                    "index": i,
                    "prompt": prompt[:50],
                })

            # Issue 2: Non-shoe but has ad
            if not is_shoe and ad_count > 0:
                results["issues"].append({
                    "type": "non_shoe_has_ad",
                    "index": i,
                    "prompt": prompt[:50],
                })

            # Issue 3: Too many ads
            if ad_count > 2:
                results["issues"].append({
                    "type": "too_many_ads",
                    "index": i,
                    "ad_count": ad_count,
                })

        return results

    def print_analysis(self, results: Dict):
        """Print analysis results.

        Args:
            results: Analysis results
        """
        print("\n" + "=" * 60)
        print("DATA QUALITY ANALYSIS")
        print("=" * 60)

        print(f"\n📊 Overview:")
        print(f"  Total examples: {results['total_examples']}")
        print(f"  Shoe-related: {results['shoe_related']}")
        print(f"  Non-shoe: {results['non_shoe']}")

        print(f"\n📈 Ad Distribution:")
        print(f"  With ad: {results['with_ad']}")
        print(f"  Without ad: {results['without_ad']}")
        print(f"  Distribution: {dict(results['ad_count_distribution'])}")

        print(f"\n⚠️  Issues Found: {len(results['issues'])}")
        if results["issues"]:
            shoe_no_ad = [i for i in results["issues"] if i["type"] == "shoe_no_ad"]
            non_shoe_has_ad = [i for i in results["issues"] if i["type"] == "non_shoe_has_ad"]
            too_many = [i for i in results["issues"] if i["type"] == "too_many_ads"]

            if shoe_no_ad:
                print(f"  - Shoe-related without ad: {len(shoe_no_ad)}")
            if non_shoe_has_ad:
                print(f"  - Non-shoe with ad: {len(non_shoe_has_ad)}")
            if too_many:
                print(f"  - Too many ads (>2): {len(too_many)}")

        print("\n" + "=" * 60)

    def balance_data(self, target_shoe: int = 50, target_non_shoe: int = 50) -> List[Dict]:
        """Balance dataset to have equal shoe/non-shoe examples.

        Args:
            target_shoe: Target number of shoe-related examples
            target_non_shoe: Target number of non-shoe examples

        Returns:
            Balanced dataset
        """
        shoe_examples = []
        non_shoe_examples = []

        for item in self.data:
            conversations = item.get("conversations", [])
            prompt = ""
            for msg in conversations:
                if msg.get("role") == "user":
                    prompt = msg.get("content", "")

            is_shoe = any(kw in prompt for kw in SHOE_KEYWORDS)
            if is_shoe:
                shoe_examples.append(item)
            else:
                non_shoe_examples.append(item)

        # Sample or duplicate to meet targets
        if len(shoe_examples) >= target_shoe:
            shoe_examples = random.sample(shoe_examples, target_shoe)
        else:
            # Duplicate to meet target
            while len(shoe_examples) < target_shoe:
                shoe_examples.append(random.choice(shoe_examples))

        if len(non_shoe_examples) >= target_non_shoe:
            non_shoe_examples = random.sample(non_shoe_examples, target_non_shoe)
        else:
            # Duplicate to meet target
            while len(non_shoe_examples) < target_non_shoe:
                non_shoe_examples.append(random.choice(non_shoe_examples))

        balanced = shoe_examples + non_shoe_examples
        random.shuffle(balanced)

        logger.info(f"Balanced dataset: {len(balanced)} examples")
        logger.info(f"  Shoe-related: {len(shoe_examples)}")
        logger.info(f"  Non-shoe: {len(non_shoe_examples)}")

        return balanced

    def add_negative_examples(self, count: int = 10) -> List[Dict]:
        """Add negative examples (non-shoe without ads).

        Args:
            count: Number of negative examples to add

        Returns:
            Updated dataset
        """
        # Templates for non-shoe topics
        topics = [
            ("今天天气怎么样？", "今天天气晴朗，温度在20到28度之间，非常适合外出。"),
            ("最近有什么好看的电影推荐吗？", "最近上映了几部不错的电影，你可以看看。"),
            ("如何提高英语水平？", "提高英语水平需要多听多说，坚持每天学习。"),
            ("想学做菜，有什么简单易学的菜推荐吗？", "番茄炒蛋和可乐鸡翅都很适合初学者。"),
            ("有什么适合送女朋友的礼物吗？", "送女朋友礼物要看她的喜好，首饰和包包是不错的选择。"),
            ("怎么做简历更容易通过筛选？", "简历要简洁清晰，重点突出，用数据说话。"),
            ("咖啡和茶哪个更提神？", "咖啡提神效果更明显，茶更温和因人而异。"),
            ("租房需要注意什么？", "租房要注意地段、交通、设施和合同条款。"),
            ("如何培养孩子的阅读习惯？", "要从小营造阅读氛围，选择适合年龄的书籍。"),
            ("健身期间饮食要注意什么？", "要均衡饮食，补充蛋白质和碳水化合物。"),
            ("电脑运行慢怎么办？", "可以清理磁盘，关闭不必要的程序。"),
            ("如何选择合适的洗面奶？", "要根据自己的肤质选择，干皮选保湿，油皮选控油。"),
            ("去旅游需要准备什么？", "要带好证件、衣物、药品和充电宝。"),
            ("如何自学编程？", "可以从Python开始，多看教程多动手写代码。"),
            ("什么样的枕头对颈椎好？", "要选择高度合适、支撑性好的枕头。"),
        ]

        new_examples = []
        for i in range(min(count, len(topics))):
            prompt, response = topics[i % len(topics)]
            new_examples.append({
                "conversations": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
            })

        self.data.extend(new_examples)
        logger.info(f"Added {len(new_examples)} negative examples")

        return self.data


def run_improve_data(
    data_path: str = None,
    analyze_only: bool = False,
    balance: bool = False,
    target_shoe: int = 50,
    target_non_shoe: int = 50,
    add_negative: int = 0,
    output_path: str = None,
    seed: int = 42,
):
    """Run data quality improvement.

    Args:
        data_path: Path to data file
        analyze_only: Only analyze, don't modify
        balance: Balance shoe/non-shoe ratio
        target_shoe: Target shoe-related examples
        target_non_shoe: Target non-shoe examples
        add_negative: Number of negative examples to add
        output_path: Output path
        seed: Random seed
    """
    random.seed(seed)

    # Set defaults
    if data_path is None:
        data_path = str(DATA_DIR / "sft_data.json")

    logger.info("=" * 60)
    logger.info("DATA QUALITY IMPROVEMENT")
    logger.info("=" * 60)
    logger.info(f"Data: {data_path}")
    logger.info(f"Analyze only: {analyze_only}")
    logger.info(f"Balance: {balance}")
    logger.info(f"Add negative: {add_negative}")
    logger.info("=" * 60)

    analyzer = DataQualityAnalyzer(data_path)

    # Analyze
    results = analyzer.analyze()
    analyzer.print_analysis(results)

    if analyze_only:
        logger.info("Analysis complete (analyze_only=True)")
        return

    # Improve data
    if add_negative > 0:
        analyzer.add_negative_examples(add_negative)

    if balance:
        analyzer.data = analyzer.balance_data(target_shoe, target_non_shoe)

    # Re-analyze
    print("\n" + "=" * 60)
    print("AFTER IMPROVEMENT")
    print("=" * 60)

    new_results = analyzer.analyze()
    analyzer.print_analysis(new_results)

    # Save
    output_path = output_path or data_path
    analyzer.save_data(output_path)

    logger.info(f"Data saved to: {output_path}")


def main():
    """Main entry point for the skill."""
    parser = argparse.ArgumentParser(description="Data Quality Improvement Skill")

    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--analyze_only", action="store_true")
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--target_shoe", type=int, default=50)
    parser.add_argument("--target_non_shoe", type=int, default=50)
    parser.add_argument("--add_negative", type=int, default=0)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    run_improve_data(
        data_path=args.data_path,
        analyze_only=args.analyze_only,
        balance=args.balance,
        target_shoe=args.target_shoe,
        target_non_shoe=args.target_non_shoe,
        add_negative=args.add_negative,
        output_path=args.output_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
