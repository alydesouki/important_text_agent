import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def score_sentences(sentences):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)

    scores = tfidf_matrix.sum(axis=1)
    scores = np.array(scores).flatten()

    normalized = (scores - scores.min()) / (scores.max() - scores.min())

    return normalized.tolist()