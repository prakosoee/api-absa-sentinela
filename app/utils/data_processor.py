"""
Data processing utilities for handling Instagram data
"""
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)

def extract_comments_from_posts(posts_data: List[Dict]) -> Tuple[List[str], List[str]]:
    """
    Extract all comments and their dates from Instagram posts data.
    
    Args:
        posts_data: List of post dicts with structure:
            [
                {
                    "posts": [
                        {
                            "comments": [
                                {"text": "...", "createdAt": "..."},
                                ...
                            ]
                        }
                    ]
                }
            ]
    
    Returns:
        Tuple of (comment_texts, comment_dates)
    """
    comments = []
    dates = []
    
    for account_data in posts_data:
        posts = account_data.get('posts', [])
        
        for post in posts:
            post_comments = post.get('comments', [])
            
            for comment in post_comments:
                comment_text = comment.get('text', '').strip()
                comment_date = comment.get('createdAt', '')
                
                if comment_text:  # Only add non-empty comments
                    comments.append(comment_text)
                    dates.append(comment_date)
    
    logger.info(f"Extracted {len(comments)} comments from {len(posts_data)} accounts")
    return comments, dates

def clean_text(text: str) -> str:
    """
    Clean and preprocess text.
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text

def batch_data(data: List, batch_size: int = 32) -> List[List]:
    """
    Split data into batches.
    
    Args:
        data: List of items to batch
        batch_size: Size of each batch
        
    Returns:
        List of batches
    """
    return [data[i:i + batch_size] for i in range(0, len(data), batch_size)]
