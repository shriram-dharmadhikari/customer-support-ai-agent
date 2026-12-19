# Customer Support AI Agent

An AI-powered customer support knowledge assistant built with Python, Gradio, and Sentence Transformers. The application uses semantic search to retrieve relevant answers from a predefined knowledge base.

## Project Overview

The Customer Support AI Agent helps users find answers to common support questions through natural-language queries.

Instead of relying only on keyword matching, it converts questions and knowledge-base entries into vector embeddings and retrieves the most relevant information using semantic similarity.

## Key Features

- **Semantic Search:** Understands the meaning of user queries using Sentence Transformers.
- **Knowledge Retrieval:** Retrieves the three most relevant knowledge-base entries.
- **Similarity Matching:** Uses cosine similarity to rank retrieved information.
- **Relevance Filtering:** Rejects queries when no sufficiently relevant knowledge is found.
- **Interactive Interface:** Provides a conversational interface using Gradio.
- **Free and Open-Source:** Uses an open-source embedding model without paid API dependencies.

## Architecture

1. User submits a natural-language question.
2. The application generates a query embedding.
3. The embedding is compared against indexed knowledge-base embeddings.
4. The most relevant entries are retrieved.
5. A relevance threshold determines whether the retrieved information is suitable.
6. The application returns the relevant knowledge or an appropriate fallback response.

## Technology Stack

- Python
- Gradio
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- Hugging Face Spaces

## Project Structure

```text
customer-support-ai-agent/
├── app.py
├── knowledge_base.json
├── requirements.txt
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/shriram-dharmadhikari/customer-support-ai-agent.git
cd customer-support-ai-agent
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

## Deployment

The application is deployed using Hugging Face Spaces.

**Live Demo:** https://huggingface.co/spaces/shriram-ai/customer-support-agent

## Testing

The application has been tested with:

- Account password recovery questions.
- Refund policy questions.
- Queries outside the available knowledge base.

It successfully retrieves relevant policy information and rejects unrelated questions when relevance is insufficient.

## Current Limitations

- Uses a predefined knowledge base rather than dynamically uploaded documents.
- Returns retrieved knowledge snippets rather than generating responses with a large language model.
- Retrieval quality depends on the embedding model and relevance threshold.
- Does not currently include persistent conversation memory or external customer-support integrations.

## Future Improvements

- Dynamic knowledge-base ingestion.
- PDF and document support.
- Conversational memory.
- LLM-based response generation.
- Evaluation metrics for retrieval quality.
- Integration with customer-support platforms.

---

**Author:** Shriram Dharmadhikari

**Project Type:** AI / NLP / Semantic Search
