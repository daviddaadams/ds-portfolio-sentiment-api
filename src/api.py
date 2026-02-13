"""
Sentiment Analysis API using FastAPI
Provides REST endpoints for analyzing text sentiment with high performance.
"""

import time
import logging
from typing import List, Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

from .model import get_analyzer, SentimentAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global analyzer instance
analyzer: SentimentAnalyzer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI.
    Handles startup and shutdown events.
    """
    # Startup: Load model
    global analyzer
    logger.info("Loading sentiment analysis model...")
    try:
        analyzer = get_analyzer()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    yield

    # Shutdown: Cleanup
    logger.info("Shutting down API...")


# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="High-performance sentiment analysis API using DistilBERT transformer model",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class TextInput(BaseModel):
    """Request model for single text analysis."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze (1-5000 characters)",
        example="This product exceeded my expectations! Highly recommend."
    )

    @validator('text')
    def validate_text(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v


class BatchTextInput(BaseModel):
    """Request model for batch text analysis."""
    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="List of texts to analyze (max 100)",
        example=[
            "Amazing quality!",
            "Very disappointed with this purchase.",
            "It's okay, nothing special."
        ]
    )

    @validator('texts')
    def validate_texts(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        if len(v) > 100:
            raise ValueError('Maximum 100 texts allowed per batch')
        return v


class SentimentResult(BaseModel):
    """Response model for sentiment analysis."""
    sentiment: str = Field(..., description="Sentiment classification: 'positive' or 'negative'")
    confidence: float = Field(..., description="Confidence score (0-1)", ge=0.0, le=1.0)
    label: int = Field(..., description="Numeric label (0=negative, 1=positive)")
    scores: Dict[str, float] = Field(..., description="Probability scores for each class")

    class Config:
        json_schema_extra = {
            "example": {
                "sentiment": "positive",
                "confidence": 0.9987,
                "label": 1,
                "scores": {
                    "negative": 0.0013,
                    "positive": 0.9987
                }
            }
        }


class AnalysisResponse(BaseModel):
    """Response model for single text analysis."""
    text: str = Field(..., description="Input text that was analyzed")
    result: SentimentResult = Field(..., description="Sentiment analysis result")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This product is amazing!",
                "result": {
                    "sentiment": "positive",
                    "confidence": 0.9987,
                    "label": 1,
                    "scores": {"negative": 0.0013, "positive": 0.9987}
                },
                "processing_time_ms": 45.23
            }
        }


class BatchAnalysisResponse(BaseModel):
    """Response model for batch text analysis."""
    results: List[Dict] = Field(..., description="List of analysis results")
    total_processed: int = Field(..., description="Number of texts processed")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
    avg_time_per_text_ms: float = Field(..., description="Average processing time per text")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_info: Dict = Field(..., description="Model information")


# API Endpoints
@app.get(
    "/",
    summary="Root endpoint",
    response_model=Dict[str, str]
)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get(
    "/health",
    summary="Health check",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK
)
async def health_check():
    """
    Health check endpoint.
    Returns API status and model information.
    """
    try:
        model_info = analyzer.get_model_info()
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_info=model_info
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unhealthy: Model not loaded"
        )


@app.post(
    "/analyze",
    summary="Analyze single text",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK
)
async def analyze_text(input_data: TextInput):
    """
    Analyze sentiment of a single text.

    Returns sentiment classification (positive/negative) with confidence score
    and detailed probability distribution.

    **Example Request:**
    ```json
    {
        "text": "This product is absolutely fantastic!"
    }
    ```

    **Example Response:**
    ```json
    {
        "text": "This product is absolutely fantastic!",
        "result": {
            "sentiment": "positive",
            "confidence": 0.9987,
            "label": 1,
            "scores": {
                "negative": 0.0013,
                "positive": 0.9987
            }
        },
        "processing_time_ms": 45.23
    }
    ```
    """
    start_time = time.time()

    try:
        result = analyzer.analyze(input_data.text)
        processing_time = (time.time() - start_time) * 1000  # Convert to ms

        return AnalysisResponse(
            text=input_data.text,
            result=SentimentResult(**result),
            processing_time_ms=round(processing_time, 2)
        )

    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during analysis"
        )


@app.post(
    "/analyze/batch",
    summary="Analyze multiple texts",
    response_model=BatchAnalysisResponse,
    status_code=status.HTTP_200_OK
)
async def analyze_batch(input_data: BatchTextInput):
    """
    Analyze sentiment of multiple texts in a single request.

    Supports up to 100 texts per batch for efficient processing.
    Uses model batching for improved performance.

    **Example Request:**
    ```json
    {
        "texts": [
            "This is amazing!",
            "Terrible experience.",
            "It's okay, nothing special."
        ]
    }
    ```

    **Example Response:**
    ```json
    {
        "results": [
            {
                "text": "This is amazing!",
                "sentiment": "positive",
                "confidence": 0.9995,
                "label": 1,
                "scores": {"negative": 0.0005, "positive": 0.9995}
            },
            ...
        ],
        "total_processed": 3,
        "processing_time_ms": 123.45,
        "avg_time_per_text_ms": 41.15
    }
    ```
    """
    start_time = time.time()

    try:
        # Analyze all texts in batch
        results = analyzer.analyze_batch(input_data.texts)

        # Combine texts with results
        combined_results = [
            {
                "text": text,
                **result
            }
            for text, result in zip(input_data.texts, results)
        ]

        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        avg_time = processing_time / len(input_data.texts)

        return BatchAnalysisResponse(
            results=combined_results,
            total_processed=len(combined_results),
            processing_time_ms=round(processing_time, 2),
            avg_time_per_text_ms=round(avg_time, 2)
        )

    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Batch analysis error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during batch analysis"
        )


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected error occurred"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
