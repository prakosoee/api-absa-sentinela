"""
ABSA service for performing aspect-based sentiment analysis
"""
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
import logging

from app.services.model_service import model_service
from app.core.config import settings
from app.core.exceptions import PredictionError

logger = logging.getLogger(__name__)

class ABSAService:
    """Service for ABSA predictions"""
    
    def __init__(self):
        self.aspects = settings.ASPECTS
        self.sentiment_labels = settings.SENTIMENT_LABELS
        self.relevance_threshold = settings.RELEVANCE_THRESHOLD
    
    def analyze_comments(self, comments: List[str]) -> List[Dict]:
        """
        Analyze a list of comments for aspect-based sentiments.
        
        Args:
            comments: List of comment texts
            
        Returns:
            List of dicts containing predictions for each comment:
            {
                'text': str,
                'food_quality': {'sentiment': str, 'confidence': float},
                'service': {'sentiment': str, 'confidence': float},
                'price': {'sentiment': str, 'confidence': float},
                'is_relevant': bool
            }
        """
        if not comments:
            return []
        
        try:
            # Get predictions from model
            logits = model_service.predict_batch(comments)
            
            # Process each comment
            results = []
            for i, comment_text in enumerate(comments):
                # Extract logits for this comment
                food_logits = logits[0][i]  # Shape: (3,)
                service_logits = logits[1][i]
                price_logits = logits[2][i]
                
                # Calculate predictions and confidences
                food_pred = self._get_prediction(food_logits)
                service_pred = self._get_prediction(service_logits)
                price_pred = self._get_prediction(price_logits)
                
                # Determine relevance based on max confidence
                max_confidence = max(
                    food_pred['confidence'],
                    service_pred['confidence'],
                    price_pred['confidence']
                )
                is_relevant = max_confidence >= self.relevance_threshold
                
                results.append({
                    'text': comment_text,
                    'food_quality': food_pred,
                    'service': service_pred,
                    'price': price_pred,
                    'is_relevant': is_relevant,
                    'max_confidence': max_confidence
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise PredictionError(f"Failed to analyze comments: {str(e)}")
    
    def _get_prediction(self, logits: torch.Tensor) -> Dict[str, any]:
        """
        Convert logits to sentiment prediction and confidence.
        
        Args:
            logits: Tensor of shape (3,) with logits for [negative, neutral, positive]
            
        Returns:
            Dict with 'sentiment' (str) and 'confidence' (float)
        """
        # Apply softmax to get probabilities
        probs = F.softmax(logits, dim=0)
        
        # Get predicted class and confidence
        confidence, predicted_class = torch.max(probs, dim=0)
        
        # Convert to Python types
        predicted_class = predicted_class.item()
        confidence = confidence.item()
        
        # Map to sentiment label
        sentiment = self.sentiment_labels[predicted_class]
        
        return {
            'sentiment': sentiment,
            'confidence': float(confidence),
            'label_id': predicted_class
        }

# Global instance
absa_service = ABSAService()
