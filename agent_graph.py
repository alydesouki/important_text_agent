from langgraph.graph import StateGraph
from typing import TypedDict

class AgentState(TypedDict):
    text: str
    language: str
    sentences: list
    scores: list
    top_sentences: list

def extract_top(state):
    sentences = state["sentences"]
    scores = state["scores"]

    ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
    top = ranked[:int(len(ranked) * 0.3)]

    state["top_sentences"] = top
    return state

builder = StateGraph(AgentState)
builder.add_node("extract_top", extract_top)
builder.set_entry_point("extract_top")

graph = builder.compile()