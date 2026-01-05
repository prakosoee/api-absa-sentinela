"""
ABSA endpoint - POST /absa
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import json
import logging
from typing import Dict

from app.models.schemas import (
    ABSAResponse, ErrorResponse, ABSAData, SummaryResponse,
    SummaryDistribution, SummaryPercentage, AspectSentiment, AspectPercentage,
    OverallSentiment, RelevanceAnalysis, TopCommentsResponse, AspectTopComments,
    SentimentTrend, TrendPoint
)
from app.services.absa_service import absa_service
from app.services.analysis_service import analysis_service
from app.utils.data_processor import extract_comments_from_posts
from app.core.config import settings
from app.core.exceptions import InvalidDataError, PredictionError

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/absa", response_model=ABSAResponse)
async def analyze_absa(file: UploadFile = File(...)):
    """
    Analyze Instagram comments using ABSA (Aspect-Based Sentiment Analysis).
    
    Upload a JSON file containing Instagram posts with comments.
    The API will analyze sentiments for food_quality, service, and price aspects.
    
    Args:
        file: JSON file upload (max 2MB)
        
    Returns:
        ABSA analysis results including:
        - Sentiment distribution and percentages
        - Overall sentiment aggregation
        - Relevance analysis
        - Top comments per aspect/sentiment
        - Daily sentiment trend
    """
    try:
        # Validate file size
        content = await file.read()
        file_size = len(content)
        
        if file_size > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE / (1024*1024)}MB"
            )
        
        # Parse JSON
        try:
            data = json.loads(content.decode('utf-8'))
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid JSON format: {str(e)}"
            )
        
        # Validate data structure
        if not isinstance(data, list):
            raise HTTPException(
                status_code=400,
                detail="JSON must be a list of account data"
            )
        
        # Extract comments and dates
        logger.info("Extracting comments from posts...")
        comments, dates = extract_comments_from_posts(data)
        
        if not comments:
            raise HTTPException(
                status_code=400,
                detail="No comments found in the uploaded data"
            )
        
        logger.info(f"Analyzing {len(comments)} comments...")
        
        # Perform ABSA predictions
        predictions = absa_service.analyze_comments(comments)
        
        # Calculate distribution
        distribution_data = analysis_service.calculate_distribution(predictions)
        
        # Calculate percentages
        percentage_data = analysis_service.calculate_percentage(distribution_data)
        
        # Calculate overall sentiment
        overall_sentiment_data = analysis_service.calculate_overall_sentiment(predictions)
        
        # Analyze relevance
        relevance_data = analysis_service.analyze_relevance(predictions)
        
        # Select top comments for each aspect/sentiment
        top_comments_data = {}
        for aspect in settings.ASPECTS:
            top_positive = analysis_service.select_top_comments(predictions, aspect, 'positive')
            top_negative = analysis_service.select_top_comments(predictions, aspect, 'negative')
            
            # Only include aspect if it has top comments
            if top_positive or top_negative:
                top_comments_data[aspect] = AspectTopComments(
                    positive=top_positive,
                    negative=top_negative
                )
        
        # Generate sentiment trend
        trend_data = analysis_service.generate_sentiment_trend(predictions, dates)
        
        # Build response
        response = ABSAResponse(
            status="success",
            message="ABSA analysis completed successfully",
            data=ABSAData(
                summary=SummaryResponse(
                    distribution=SummaryDistribution(
                        food_quality=AspectSentiment(**distribution_data['food_quality']),
                        service=AspectSentiment(**distribution_data['service']),
                        price=AspectSentiment(**distribution_data['price'])
                    ),
                    percentage=SummaryPercentage(
                        food_quality=AspectPercentage(**percentage_data['food_quality']),
                        service=AspectPercentage(**percentage_data['service']),
                        price=AspectPercentage(**percentage_data['price'])
                    ),
                    overall_sentiment=OverallSentiment(**overall_sentiment_data)
                ),
                relevance_analysis=RelevanceAnalysis(**relevance_data),
                top_comments=TopCommentsResponse(**top_comments_data),
                sentiment_trend=SentimentTrend(
                    granularity="daily",
                    trend=[TrendPoint(**point) for point in trend_data]
                )
            )
        )
        
        logger.info("Analysis completed successfully")
        return response
        
    except HTTPException:
        raise
    except InvalidDataError as e:
        logger.error(f"Invalid data: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except PredictionError as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )
