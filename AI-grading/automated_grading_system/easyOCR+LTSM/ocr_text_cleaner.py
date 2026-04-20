"""
OCR Text Cleaner and Question-Answer Extractor
Cleans OCR extracted text and extracts question and answer pairs
"""

import re
import logging

logger = logging.getLogger(__name__)

def clean_ocr_text(text):
    """
    Clean common OCR noise and artifacts
    
    Args:
        text (str): Raw OCR text
        
    Returns:
        str: Cleaned text
    """
    if not text:
        return ""
    
    # Convert to string if not already
    text = str(text)
    
    # Normalize whitespace and line breaks
    text = re.sub(r'[\r\n]+', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    
    # Remove single isolated letters (common OCR noise)
    text = re.sub(r'(?<!\w)\w(?!\w)', '', text)
    
    # Remove excessive punctuation and random symbols
    text = re.sub(r'[^\w\s\.,!?\-:;]', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    
    # Fix hyphenation and broken words
    text = re.sub(r'-\s+', '', text)
    
    # Remove repeated punctuation sequences
    text = re.sub(r'([\.,!?\-:;]){2,}', '\1', text)
    
    # Remove words that are likely OCR noise
    words = text.split()
    cleaned_words = []
    for word in words:
        if len(word) < 2:
            continue
        alpha_count = sum(1 for c in word if c.isalpha())
        if alpha_count / len(word) < 0.5:
            continue
        if not re.search(r'[aeiouAEIOU]', word):
            continue
        if re.search(r'[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]{4,}', word):
            continue
        cleaned_words.append(word)
    
    text = ' '.join(cleaned_words)
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return text

def extract_question_answer_pair(raw_text):
    """
    Extract question and answer from OCR text
    
    Args:
        raw_text (str): Raw OCR extracted text
        
    Returns:
        dict: {
            'is_valid': bool,
            'question': str,
            'answer': str
        }
    """
    try:
        # Clean the text first
        cleaned_text = clean_ocr_text(raw_text)
        
        if not cleaned_text:
            return {
                'is_valid': False,
                'question': '',
                'answer': ''
            }
        
        # Look for common patterns to separate question and answer
        patterns = [
            r'Question[:\s]*(.*?)\s*Answer[:\s]*(.*)',
            r'Q[:\s]*(.*?)\s*A[:\s]*(.*)',
            r'(.*?)\s*Ans[:\s]*(.*)',
            r'(.*?)\s*Answer[:\s]*(.*)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, cleaned_text, re.IGNORECASE | re.DOTALL)
            if match:
                question = match.group(1).strip()
                answer = match.group(2).strip()
                if question and answer:
                    return {
                        'is_valid': True,
                        'question': question,
                        'answer': answer
                    }
        
        # If we detect an answer marker but no clear question, split on the first answer keyword
        answer_markers = ['Answer', 'Ans', 'A:']
        for marker in answer_markers:
            parts = re.split(rf'\b{re.escape(marker)}\b', cleaned_text, flags=re.IGNORECASE)
            if len(parts) >= 2:
                question_part = parts[0].strip()
                answer_part = parts[1].strip()
                if answer_part:
                    return {
                        'is_valid': True,
                        'question': question_part if question_part else 'Question not extracted from image',
                        'answer': answer_part
                    }
        
        # If no clear separation found, assume the entire text is the answer
        return {
            'is_valid': True,
            'question': 'Question not extracted from image',
            'answer': cleaned_text
        }
        
    except Exception as e:
        logger.error(f"Error extracting Q&A pair: {e}")
        return {
            'is_valid': False,
            'question': '',
            'answer': ''
        }