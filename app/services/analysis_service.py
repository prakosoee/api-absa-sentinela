"""
Analysis service for aggregating and analyzing ABSA results
"""
from typing import List, Dict, Tuple
from collections import defaultdict
from datetime import datetime
import logging

from app.core.config import settings

logger = logging.getLogger(__name__)

class AnalysisService:
    """Service for analyzing and aggregating ABSA results"""
    
    def __init__(self):
        self.aspects = settings.ASPECTS
        self.top_comments_count = settings.TOP_COMMENTS_COUNT
    
    def calculate_distribution(self, predictions: List[Dict]) -> Dict[str, Dict[str, int]]:
        """
        Calculate sentiment distribution for each aspect.
        
        Args:
            predictions: List of prediction dicts from ABSAService
            
        Returns:
            Dict mapping aspect to sentiment counts:
            {
                'food_quality': {'positive': 10, 'negative': 2, 'neutral': 50},
                'service': {...},
                'price': {...}
            }
        """
        distribution = {
            aspect: {'positive': 0, 'negative': 0, 'neutral': 0}
            for aspect in self.aspects
        }
        
        for pred in predictions:
            for aspect in self.aspects:
                sentiment = pred[aspect]['sentiment']
                distribution[aspect][sentiment] += 1
        
        return distribution
    
    def calculate_percentage(
        self, 
        distribution: Dict[str, Dict[str, int]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate percentage distribution for each aspect.
        
        Args:
            distribution: Sentiment counts per aspect
            
        Returns:
            Dict mapping aspect to sentiment percentages
        """
        percentage = {}
        
        for aspect, counts in distribution.items():
            total = sum(counts.values())
            if total == 0:
                percentage[aspect] = {'positive': 0.0, 'negative': 0.0, 'neutral': 0.0}
            else:
                percentage[aspect] = {
                    sentiment: round((count / total) * 100, 2)
                    for sentiment, count in counts.items()
                }
        
        return percentage
    
    def calculate_overall_sentiment(self, predictions: List[Dict]) -> Dict[str, int]:
        """
        Calculate overall sentiment across all aspects.
        Uses the strongest sentiment (highest confidence) from each comment.
        
        Args:
            predictions: List of prediction dicts
            
        Returns:
            Dict with overall sentiment counts
        """
        overall = {'positive': 0, 'negative': 0, 'neutral': 0}
        
        for pred in predictions:
            # Find the aspect with highest confidence
            max_confidence = 0
            dominant_sentiment = 'neutral'
            
            for aspect in self.aspects:
                confidence = pred[aspect]['confidence']
                sentiment = pred[aspect]['sentiment']
                
                if confidence > max_confidence:
                    max_confidence = confidence
                    dominant_sentiment = sentiment
            
            overall[dominant_sentiment] += 1
        
        return overall
    
    def analyze_relevance(self, predictions: List[Dict]) -> Dict[str, any]:
        """
        Analyze comment relevance to F&B aspects.
        
        Args:
            predictions: List of prediction dicts
            
        Returns:
            Dict with relevance statistics
        """
        relevant_count = sum(1 for pred in predictions if pred['is_relevant'])
        non_relevant_count = len(predictions) - relevant_count
        
        total = len(predictions)
        ratio_percent = round((relevant_count / total) * 100, 2) if total > 0 else 0.0
        
        return {
            'relevant_comments': relevant_count,
            'non_relevant_comments': non_relevant_count,
            'relevant_ratio_percent': ratio_percent
        }
    
    def select_top_comments(
        self, 
        predictions: List[Dict], 
        aspect: str, 
        sentiment: str
    ) -> List[str]:
        """
        Select top comments for a specific aspect and sentiment.
        Selection based on confidence × text length.
        
        Args:
            predictions: List of prediction dicts
            aspect: Target aspect (food_quality, service, price)
            sentiment: Target sentiment (positive, negative, neutral)
            
        Returns:
            List of top comment texts
        """
        # Filter comments by aspect sentiment
        matching = [
            pred for pred in predictions
            if pred[aspect]['sentiment'] == sentiment
        ]
        
        if not matching:
            return []
        
        # Score by confidence × length
        scored = [
            (
                pred['text'],
                pred[aspect]['confidence'] * len(pred['text'])
            )
            for pred in matching
        ]
        
        # Sort by score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # Return top N texts
        top_texts = [text for text, score in scored[:self.top_comments_count]]
        
        return top_texts
    
    def generate_sentiment_trend(
        self, 
        predictions: List[Dict], 
        dates: List[str]
    ) -> List[Dict]:
        """
        Generate daily sentiment trend.
        
        Args:
            predictions: List of prediction dicts
            dates: List of date strings corresponding to each prediction
            
        Returns:
            List of trend points: [{'date': '2025-11-18', 'positive': 10, ...}, ...]
        """
        # Group by date
        daily_sentiments = defaultdict(lambda: {'positive': 0, 'negative': 0, 'neutral': 0})
        
        for pred, date_str in zip(predictions, dates):
            # Parse date (assuming format: "2025-11-18 06:48:17")
            try:
                date_only = date_str.split()[0]  # Extract date part
            except:
                continue
            
            # Find dominant sentiment for this prediction
            max_confidence = 0
            dominant_sentiment = 'neutral'
            
            for aspect in self.aspects:
                confidence = pred[aspect]['confidence']
                sentiment = pred[aspect]['sentiment']
                
                if confidence > max_confidence:
                    max_confidence = confidence
                    dominant_sentiment = sentiment
            
            daily_sentiments[date_only][dominant_sentiment] += 1
        
        # Convert to sorted list
        trend = [
            {
                'date': date,
                'positive': counts['positive'],
                'negative': counts['negative'],
                'neutral': counts['neutral']
            }
            for date, counts in sorted(daily_sentiments.items())
        ]
        
        return trend

# Global instance
analysis_service = AnalysisService()
