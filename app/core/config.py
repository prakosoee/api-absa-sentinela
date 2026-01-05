"""
Core configuration for the ABSA API
"""
from pathlib import Path
from typing import Dict, List

class Settings:
    """Application settings"""
    
    # API Settings
    API_V1_PREFIX: str = "/api/v1"
    PROJECT_NAME: str = "ABSA Sentinela API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "Aspect-Based Sentiment Analysis API for F&B Comments"
    
    # File Upload Settings
    MAX_UPLOAD_SIZE: int = 2 * 1024 * 1024  # 2MB in bytes
    
    # Model Settings
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    MODEL_PATH: Path = BASE_DIR / "absa-fnb-model"
    
    # ABSA Aspects
    ASPECTS: List[str] = ["food_quality", "service", "price"]
    
    # Sentiment Labels (mapping dari model output)
    SENTIMENT_LABELS: Dict[int, str] = {
        0: "negative",
        1: "neutral", 
        2: "positive"
    }
    
    # Top Comments Settings
    TOP_COMMENTS_COUNT: int = 2
    
    # Relevance Threshold (confidence threshold untuk menentukan relevance)
    RELEVANCE_THRESHOLD: float = 0.4
    
    # CORS Settings
    CORS_ORIGINS: List[str] = ["*"]
    
settings = Settings()
