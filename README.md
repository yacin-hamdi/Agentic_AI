# LLM Engineering

These are my personal notes, notebooks, scripts, and applications from when I was learning Agentic AI and Large Language Model engineering — covering everything from basic API calls and prompt design all the way to Retrieval-Augmented Generation (RAG), fine-tuning, tool calling, and autonomous agents.

---

## Overview

This repository houses the notebooks and code samples I compiled while learning Agentic AI. Each notebook and module tackles a different facet of working with large language models and agents:

- **APIs & Prompting**: Calling Gemini and local Ollama models.
- **Gradio Interfaces**: Building chat interfaces with history and streaming.
- **Tool Calling**: Function calling for search/data retrieval.
- **Agents**: Autonomous link-scraping and brochure-generating agent.
- **RAG (Retrieval-Augmented Generation)**: End-to-end pipeline (document ingestion, advanced LLM-based chunking, vector storage with Chroma, evaluation dashboard).
- **Fine-Tuning**: Preprocessing dataset and PyTorch Deep Neural Network (DNN) for price prediction.

---

## Project Structure

```
.
├── exercises.ipynb              # Multi-model Q&A (Gemini + Ollama)
├── ollama.ipynb                 # Local Ollama - web scraping, tokenization
├── llm_gradio.ipynb             # Gradio chat interface with streaming and history
├── openai_tool_calling.ipynb    # Tool calling with Gradio UI
├── website_agent.ipynb          # Autonomous scraping & brochure agent
├── hugging_face.ipynb           # Hugging Face pipelines (Stable Diffusion XL, TTS)
│
├── rag/                         # Retrieval-Augmented Generation
│   ├── knowledge/               # Markdown docs (company/product info)
│   ├── implementation/          # Basic RAG (LangChain + Chroma + NVIDIA embeddings)
│   ├── pro_implementation/      # Advanced RAG (LLM-assisted chunking)
│   ├── evaluation/              # RAG metric evaluation scripts
│   ├── app.py                   # Gradio Q&A application
│   └── evaluator.py             # Gradio RAG evaluation dashboard
│
└── fine_tuning/                 # Fine-tuning & price prediction
    ├── data_preprocess.ipynb    # Data preparation
    ├── base_line.ipynb          # Baseline evaluation
    ├── fine_tune_llm.ipynb      # LLM fine-tuning notebook
    └── pricer/                  # PyTorch Deep Neural Network pricer
```

---

## Tech Stack

- **LLMs & API**: Gemini, Ollama, OpenAI, LiteLLM, NVIDIA NIM
- **Frameworks**: LangChain, PyTorch, Hugging Face Transformers
- **Database**: ChromaDB (Vector Store)
- **UI**: Gradio
- **Package Manager**: uv
