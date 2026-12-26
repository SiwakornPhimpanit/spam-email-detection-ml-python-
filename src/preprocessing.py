import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()


def clean(text):
    text = re.sub(r"^\s*subject\s*:", "", str(text).lower())
    words = re.findall("[a-z]+|[0-9]+", text)
    return " ".join(stemmer.stem(w) for w in words if w not in ENGLISH_STOP_WORDS)
