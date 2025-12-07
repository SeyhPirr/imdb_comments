import re 
import string
import random
from typing import List, Tuple

def replace_punctuation_with_space(text: str) -> str:
    result_chars = []

    for ch in text:
        if ch in string.punctuation:
            result_chars.append(' ')
        else:
            result_chars.append(ch)
    cleaned_text = ''.join(result_chars)
    return cleaned_text

def clean_text (text: str) -> str:
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = replace_punctuation_with_space(text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    return text


