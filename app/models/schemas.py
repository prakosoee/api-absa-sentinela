"""
Pydantic schemas for request and response validation
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional

# Response Models

class AspectSentiment(BaseModel):
    """Sentiment counts for a single aspect"""
    positive: int = Field(..., description="Number of positive sentiments")
    negative: int = Field(..., description="Number of negative sentiments")
    neutral: int = Field(..., description="Number of neutral sentiments")

class AspectPercentage(BaseModel):
    """Sentiment percentages for a single aspect"""
    positive: float = Field(..., description="Percentage of positive sentiments")
    negative: float = Field(..., description="Percentage of negative sentiments")
    neutral: float = Field(..., description="Percentage of neutral sentiments")

class SummaryDistribution(BaseModel):
    """Distribution of sentiments across all aspects"""
    food_quality: AspectSentiment
    service: AspectSentiment
    price: AspectSentiment

class SummaryPercentage(BaseModel):
    """Percentage distribution across all aspects"""
    food_quality: AspectPercentage
    service: AspectPercentage
    price: AspectPercentage

class OverallSentiment(BaseModel):
    """Overall sentiment aggregation"""
    positive: int
    negative: int
    neutral: int

class SummaryResponse(BaseModel):
    """Summary statistics"""
    distribution: SummaryDistribution
    percentage: SummaryPercentage
    overall_sentiment: OverallSentiment

class RelevanceAnalysis(BaseModel):
    """Relevance analysis statistics"""
    relevant_comments: int = Field(..., description="Number of F&B relevant comments")
    non_relevant_comments: int = Field(..., description="Number of non-relevant comments")
    relevant_ratio_percent: float = Field(..., description="Percentage of relevant comments")

class AspectTopComments(BaseModel):
    """Top comments for different sentiments"""
    positive: List[str] = Field(default_factory=list)
    negative: List[str] = Field(default_factory=list)

class TopCommentsResponse(BaseModel):
    """Top comments per aspect"""
    food_quality: Optional[AspectTopComments] = None
    service: Optional[AspectTopComments] = None
    price: Optional[AspectTopComments] = None

class TrendPoint(BaseModel):
    """Single point in sentiment trend"""
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    positive: int
    negative: int
    neutral: int

class SentimentTrend(BaseModel):
    """Sentiment trend over time"""
    granularity: str = Field(default="daily", description="Trend granularity")
    trend: List[TrendPoint]

class ABSAData(BaseModel):
    """Complete ABSA analysis data"""
    summary: SummaryResponse
    relevance_analysis: RelevanceAnalysis
    top_comments: TopCommentsResponse
    sentiment_trend: SentimentTrend

class ABSAResponse(BaseModel):
    """Complete ABSA API response"""
    status: str = Field(..., description="Response status")
    message: str = Field(..., description="Response message")
    data: ABSAData

class ErrorResponse(BaseModel):
    """Error response"""
    status: str = Field(default="error")
    message: str
    detail: Optional[str] = None
