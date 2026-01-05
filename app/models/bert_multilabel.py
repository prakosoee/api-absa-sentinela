"""
Custom BERT model for multi-label classification
"""
import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel
from typing import Optional, Tuple

class BertForMultiLabelClassification(BertPreTrainedModel):
    """
    BERT model for multi-label classification with multiple aspects.
    Each aspect has its own classification head.
    """
    
    def __init__(self, config):
        super().__init__(config)
        self.num_labels_list = config.num_labels_list  # [3, 3, 3] for 3 aspects
        self.bert = BertModel(config)
        
        # Dropout
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None 
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        
        # Create separate classifier heads for each aspect
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, num_labels)
            for num_labels in self.num_labels_list
        ])
        
        # Initialize weights
        self.post_init()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass through the model
        
        Returns:
            Tuple of logits for each aspect: (food_quality_logits, service_logits, price_logits)
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # Get BERT outputs
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Use [CLS] token representation
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        
        # Get logits from each classifier head
        logits_list = [classifier(pooled_output) for classifier in self.classifiers]
        
        # Return as tuple: (food_quality, service, price)
        return tuple(logits_list)
