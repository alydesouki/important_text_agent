import json
from loader import load_document
from processor import clean_text, detect_language, split_sentences
from scorer import score_sentences
from agent_graph import graph

file_path = input("Enter file path: ")

# 1 Load
text = load_document(file_path)

# 2 Clean
text = clean_text(text)

# 3 Detect Language
language = detect_language(text)

# 4 Split
sentences = split_sentences(text)

# 5 Score
scores = score_sentences(sentences)

# 6 LangGraph execution
state = {
    "text": text,
    "language": language,
    "sentences": sentences,
    "scores": scores,
    "top_sentences": []
}

result = graph.invoke(state)

# 7 JSON Output
output = {
    "language": language,
    "sentences": [
        {"text": s, "importance_score": float(sc)}
        for s, sc in zip(sentences, scores)
    ],
    "top_ranked": [
        {"text": s, "importance_score": float(sc)}
        for s, sc in result["top_sentences"]
    ]
}

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=4)

print("✅ Extraction complete. Saved to output.json")