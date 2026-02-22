import re
from langdetect import detect

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def detect_language(text):
    return detect(text)

def split_sentences(text):
    return re.split(r'(?<=[.!؟]) +', text)