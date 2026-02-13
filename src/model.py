"""
Sentiment Analysis Model using DistilBERT
This module provides a wrapper around HuggingFace's transformers
for sentiment classification with confidence scoring.
"""

import logging
from typing import Dict, List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    A sentiment analysis model using DistilBERT fine-tuned on SST-2.

    This model uses the pre-trained 'distilbert-base-uncased-finetuned-sst-2-english'
    which is optimized for binary sentiment classification (positive/negative).

    Attributes:
        model_name (str): HuggingFace model identifier
        device (str): Computing device ('cuda' or 'cpu')
        tokenizer: HuggingFace tokenizer instance
        model: HuggingFace model instance
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
        device: Optional[str] = None
    ):
        """
        Initialize the sentiment analyzer.

        Args:
            model_name: HuggingFace model identifier
            device: Computing device ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.model_name = model_name
        self.device = device or self._get_device()

        logger.info(f"Loading model: {model_name}")
        logger.info(f"Using device: {self.device}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _get_device(self) -> str:
        """Detect the best available computing device."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"  # Apple Silicon GPU
        else:
            return "cpu"

    def analyze(self, text: str) -> Dict[str, any]:
        """
        Analyze sentiment of a single text.

        Args:
            text: Input text to analyze

        Returns:
            Dictionary containing:
                - sentiment: 'positive' or 'negative'
                - confidence: float between 0 and 1
                - label: int (0 for negative, 1 for positive)
                - scores: dict with both class probabilities

        Example:
            >>> analyzer = SentimentAnalyzer()
            >>> result = analyzer.analyze("This product is amazing!")
            >>> print(result['sentiment'])
            'positive'
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)

            # Get model predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # Convert to probabilities using softmax
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            probabilities = probabilities.cpu().numpy()[0]

            # Get predicted class and confidence
            predicted_class = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_class])

            # Map to sentiment labels
            sentiment_label = "positive" if predicted_class == 1 else "negative"

            return {
                "sentiment": sentiment_label,
                "confidence": confidence,
                "label": predicted_class,
                "scores": {
                    "negative": float(probabilities[0]),
                    "positive": float(probabilities[1])
                }
            }

        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            raise

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, any]]:
        """
        Analyze sentiment of multiple texts efficiently using batching.

        Args:
            texts: List of input texts to analyze

        Returns:
            List of dictionaries, each containing sentiment analysis results

        Example:
            >>> analyzer = SentimentAnalyzer()
            >>> texts = ["Great!", "Terrible product"]
            >>> results = analyzer.analyze_batch(texts)
            >>> print(results[0]['sentiment'])
            'positive'
        """
        if not texts:
            raise ValueError("Text list cannot be empty")

        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("All texts are empty")

        try:
            # Tokenize all inputs
            inputs = self.tokenizer(
                valid_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)

            # Get model predictions for batch
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # Convert to probabilities
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            probabilities = probabilities.cpu().numpy()

            # Process results
            results = []
            for probs in probabilities:
                predicted_class = int(np.argmax(probs))
                confidence = float(probs[predicted_class])
                sentiment_label = "positive" if predicted_class == 1 else "negative"

                results.append({
                    "sentiment": sentiment_label,
                    "confidence": confidence,
                    "label": predicted_class,
                    "scores": {
                        "negative": float(probs[0]),
                        "positive": float(probs[1])
                    }
                })

            return results

        except Exception as e:
            logger.error(f"Error during batch analysis: {e}")
            raise

    def get_model_info(self) -> Dict[str, str]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model metadata
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "architecture": "DistilBERT",
            "task": "Binary Sentiment Classification",
            "classes": ["negative", "positive"]
        }


# Singleton instance for API usage
_analyzer_instance: Optional[SentimentAnalyzer] = None


def get_analyzer() -> SentimentAnalyzer:
    """
    Get or create a singleton instance of SentimentAnalyzer.
    This ensures the model is loaded only once across the application.

    Returns:
        SentimentAnalyzer instance
    """
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = SentimentAnalyzer()
    return _analyzer_instance
