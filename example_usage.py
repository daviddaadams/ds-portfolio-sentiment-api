"""
Example usage of the Sentiment Analysis API
Demonstrates both single and batch analysis
"""

import requests
import json
from typing import List, Dict

# API Configuration
API_URL = "http://localhost:8000"


def analyze_single(text: str) -> Dict:
    """Analyze sentiment of a single text."""
    response = requests.post(
        f"{API_URL}/analyze",
        json={"text": text}
    )
    response.raise_for_status()
    return response.json()


def analyze_batch(texts: List[str]) -> Dict:
    """Analyze sentiment of multiple texts."""
    response = requests.post(
        f"{API_URL}/analyze/batch",
        json={"texts": texts}
    )
    response.raise_for_status()
    return response.json()


def health_check() -> Dict:
    """Check API health status."""
    response = requests.get(f"{API_URL}/health")
    response.raise_for_status()
    return response.json()


def print_result(text: str, result: Dict):
    """Pretty print a sentiment analysis result."""
    sentiment = result.get('sentiment', 'N/A')
    confidence = result.get('confidence', 0)

    # Color coding
    color = '\033[92m' if sentiment == 'positive' else '\033[91m'  # Green or Red
    reset = '\033[0m'

    print(f"\n📝 Text: {text}")
    print(f"{color}😊 Sentiment: {sentiment.upper()}{reset}")
    print(f"📊 Confidence: {confidence:.2%}")
    print(f"📈 Scores: Positive={result['scores']['positive']:.4f}, "
          f"Negative={result['scores']['negative']:.4f}")


def main():
    """Run example analyses."""
    print("=" * 80)
    print("🎭 Sentiment Analysis API - Example Usage")
    print("=" * 80)

    # 1. Health Check
    print("\n1️⃣  Health Check")
    print("-" * 80)
    try:
        health = health_check()
        print(f"✅ API Status: {health['status']}")
        print(f"🤖 Model: {health['model_info']['model_name']}")
        print(f"💻 Device: {health['model_info']['device']}")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure the API is running: uvicorn src.api:app --reload")
        return

    # 2. Single Text Analysis
    print("\n2️⃣  Single Text Analysis")
    print("-" * 80)

    examples = [
        "This product exceeded all my expectations! Absolutely love it!",
        "Terrible quality. Complete waste of money. Very disappointed.",
        "It's okay, nothing special. Average product.",
        "Best purchase ever! Can't recommend this enough!",
        "The worst customer service I've ever experienced."
    ]

    for text in examples:
        try:
            result = analyze_single(text)
            print_result(text, result['result'])
            print(f"⏱️  Processing time: {result['processing_time_ms']:.2f}ms")
        except Exception as e:
            print(f"❌ Error analyzing text: {e}")

    # 3. Batch Analysis
    print("\n\n3️⃣  Batch Analysis")
    print("-" * 80)

    batch_texts = [
        "Amazing quality! Highly recommend!",
        "Not satisfied with this purchase.",
        "Good value for money.",
        "Excellent service and fast delivery!",
        "Product broke after one week.",
        "Decent, but I expected better.",
        "Absolutely fantastic! Five stars!",
        "Poor packaging, arrived damaged."
    ]

    print(f"📦 Analyzing {len(batch_texts)} texts in batch...\n")

    try:
        batch_result = analyze_batch(batch_texts)

        print(f"✅ Total processed: {batch_result['total_processed']}")
        print(f"⏱️  Total time: {batch_result['processing_time_ms']:.2f}ms")
        print(f"⚡ Avg time per text: {batch_result['avg_time_per_text_ms']:.2f}ms")

        # Group by sentiment
        positive = [r for r in batch_result['results'] if r['sentiment'] == 'positive']
        negative = [r for r in batch_result['results'] if r['sentiment'] == 'negative']

        print(f"\n📊 Results:")
        print(f"   Positive: {len(positive)} ({len(positive)/len(batch_texts)*100:.1f}%)")
        print(f"   Negative: {len(negative)} ({len(negative)/len(batch_texts)*100:.1f}%)")

        # Show detailed results
        print("\n📋 Detailed Results:")
        for i, result in enumerate(batch_result['results'], 1):
            sentiment_emoji = "😊" if result['sentiment'] == 'positive' else "😞"
            print(f"\n   {i}. {sentiment_emoji} {result['sentiment'].upper()} "
                  f"({result['confidence']:.2%})")
            print(f"      \"{result['text'][:60]}...\"" if len(result['text']) > 60
                  else f"      \"{result['text']}\"")

    except Exception as e:
        print(f"❌ Error in batch analysis: {e}")

    # 4. Product Review Analysis
    print("\n\n4️⃣  Real-world Example: Product Reviews")
    print("-" * 80)

    product_reviews = [
        "The camera quality is outstanding! Battery lasts all day too.",
        "Screen cracked after one week. Very poor build quality.",
        "Good phone but a bit overpriced for the features.",
        "Customer support was helpful when I had issues.",
        "Constant crashes and freezing. Software is buggy."
    ]

    print("Analyzing product reviews to determine overall sentiment...\n")

    try:
        results = analyze_batch(product_reviews)

        # Calculate average sentiment
        positive_count = sum(1 for r in results['results'] if r['sentiment'] == 'positive')
        avg_confidence = sum(r['confidence'] for r in results['results']) / len(results['results'])

        print(f"📊 Summary:")
        print(f"   Total reviews: {len(product_reviews)}")
        print(f"   Positive: {positive_count}")
        print(f"   Negative: {len(product_reviews) - positive_count}")
        print(f"   Average confidence: {avg_confidence:.2%}")

        overall = "POSITIVE" if positive_count > len(product_reviews) / 2 else "NEGATIVE"
        overall_emoji = "😊" if overall == "POSITIVE" else "😞"

        print(f"\n   {overall_emoji} Overall Product Sentiment: {overall}")

    except Exception as e:
        print(f"❌ Error: {e}")

    print("\n" + "=" * 80)
    print("✅ Examples completed!")
    print("=" * 80)
    print("\n💡 Tips:")
    print("   - Visit http://localhost:8000/docs for interactive API documentation")
    print("   - Check LEARN.md to understand how the model works")
    print("   - Run notebooks/exploration.ipynb for detailed analysis")
    print("\n")


if __name__ == "__main__":
    main()
