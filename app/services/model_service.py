"""
Model service for loading and managing the ABSA model.
Implements singleton pattern to load model only once at startup.
"""
import torch
from transformers import AutoTokenizer
from pathlib import Path
from typing import Optional, List, Tuple
import logging

from app.models.bert_multilabel import BertForMultiLabelClassification
from app.core.config import settings
from app.core.exceptions import ModelLoadError

logger = logging.getLogger(__name__)

class ModelService:
    """
    Singleton service for managing the ABSA model.
    Model is loaded once at application startup.
    """
    _instance: Optional['ModelService'] = None
    _model: Optional[BertForMultiLabelClassification] = None
    _tokenizer: Optional[AutoTokenizer] = None
    _device: Optional[torch.device] = None
    
    def __new__(cls):
        """Ensure singleton pattern"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def load_model(self) -> None:
        """
        Load the fine-tuned BERT model and tokenizer.
        This should be called once during application startup.
        """
        if self._model is not None:
            logger.info("Model already loaded, skipping...")
            return
        
        try:
            logger.info(f"Loading model from {settings.MODEL_PATH}")
            
            # Determine device (GPU if available, else CPU)
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Using device: {self._device}")
            
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(settings.MODEL_PATH),
                local_files_only=True
            )
            
            # Load model
            logger.info("Loading model...")
            self._model = BertForMultiLabelClassification.from_pretrained(
                str(settings.MODEL_PATH),
                local_files_only=True
            )
            
            # Move model to device
            self._model.to(self._device)
            self._model.eval()  # Set to evaluation mode
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise ModelLoadError(f"Failed to load model: {str(e)}")
    
    def get_model(self) -> BertForMultiLabelClassification:
        """Get the loaded model instance"""
        if self._model is None:
            raise ModelLoadError("Model not loaded. Call load_model() first.")
        return self._model
    
    def get_tokenizer(self) -> AutoTokenizer:
        """Get the tokenizer instance"""
        if self._tokenizer is None:
            raise ModelLoadError("Tokenizer not loaded. Call load_model() first.")
        return self._tokenizer
    
    def get_device(self) -> torch.device:
        """Get the device being used"""
        if self._device is None:
            raise ModelLoadError("Device not set. Call load_model() first.")
        return self._device
    
    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict sentiments for a batch of texts.
        
        Args:
            texts: List of text strings to analyze
            
        Returns:
            Tuple of logits tensors (food_quality_logits, service_logits, price_logits)
            Each tensor has shape (batch_size, 3)
        """
        if not texts:
            raise ValueError("Empty text list provided")
        
        model = self.get_model()
        tokenizer = self.get_tokenizer()
        device = self.get_device()
        
        # Tokenize inputs
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Get predictions
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # logits is a tuple: (food_quality, service, price)
        return logits

# Global instance
model_service = ModelService()
