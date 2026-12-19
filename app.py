
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Configuration
BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3
MIN_SIMILARITY = 0.30

torch.set_num_threads(2)


# Load knowledge base
def load_knowledge_base():
    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError("knowledge_base.json was not found.")

    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, list) or not documents:
        raise ValueError("Knowledge base must contain documents.")

    required_fields = {"id", "category", "title", "content"}

    for document in documents:
        if not required_fields.issubset(document):
            raise ValueError(f"Invalid knowledge document: {document}")

    return documents


# Load embedding model
print("Loading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully.")


# Create knowledge index
knowledge_documents = load_knowledge_base()

document_texts = [
    f"{doc['title']}. {doc['category']}. {doc['content']}"
    for doc in knowledge_documents
]

document_embeddings = embedding_model.encode(
    document_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False
)

print(f"Indexed {len(knowledge_documents)} knowledge documents.")


# Semantic document retrieval
def retrieve_documents(query, top_k=TOP_K):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    similarities = np.dot(document_embeddings, query_embedding)

    ranked_indices = np.argsort(similarities)[::-1]

    results = []

    for index in ranked_indices[:top_k]:
        results.append({
            "document": knowledge_documents[int(index)],
            "similarity": float(similarities[index])
        })

    return results


# Customer support agent
def customer_support_agent(message, history):
    if not isinstance(message, str) or not message.strip():
        return "Please enter a question."

    query = message.strip()

    if len(query) > 1000:
        return "Please keep your question under 1000 characters."

    results = retrieve_documents(query)

    if not results:
        return (
            "I couldn't find relevant information. "
            "Please contact human support."
        )

    best_match = results[0]

    if best_match["similarity"] < MIN_SIMILARITY:
        return (
            "I couldn't find sufficiently relevant information "
            "in the knowledge base. Please contact human support."
        )

    response_parts = [
        "### Here is what I found in our knowledge base:\n"
    ]

    for result in results:
        if result["similarity"] < MIN_SIMILARITY:
            continue

        document = result["document"]

        response_parts.append(
            f"**{document['title']}**\n\n"
            f"{document['content']}\n\n"
            f"*Source: {document['id']} | "
            f"Similarity: {result['similarity']:.3f}*"
        )

    response_parts.append(
        "\n---\n"
        "*This response is retrieved from the demonstration "
        "knowledge base. Contact human support for further assistance.*"
    )

    return "\n\n".join(response_parts)


# Chat interface
demo = gr.ChatInterface(
    fn=customer_support_agent,
    title="Intelligent Customer Support Agent",
    description=(
        "Ask questions in natural language. "
        "The system uses semantic search to retrieve "
        "relevant information from its knowledge base."
    ),
    examples=[
        "I cannot remember my login credentials.",
        "When can I speak with the support team?",
        "How do I get my money back?",
        "I want to change my registered email.",
        "How can I stop my recurring subscription?",
        "How do I secure my account?"
    ]
)


if __name__ == "__main__":
    demo.launch()
