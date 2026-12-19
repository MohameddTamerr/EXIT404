# EXIT404

> The exit is not found. Yet.

## Project Overview

EXIT404 is an interactive Agentic RAG-powered escape room that combines
natural language processing, multi-hop reasoning, adaptive puzzle-solving,
self-correction, and human-AI collaboration.

## Core Features

- Semantic retrieval and vector databases
- Traditional RAG and Agentic RAG
- LangChain and LangGraph orchestration
- Intent classification and conditional routing
- Iterative feedback and self-correction
- Human-in-the-loop and checkpointing
- Adaptive hint generation
- Interactive game environments
- Experimental evaluation and benchmarking

## Candidate Datasets

- EscapeBench
- AgentEscapeBench
- MuSiQue
- VisEscape (Optional)

Dataset integration is subject to license verification
and compatibility assessment.

## Team Members

| Member | Responsibility |
|--------|----------------|
| Mohamed | Data Engineering & Retrieval |
| Farida | Agentic RAG & LangGraph |
| Menna | AI Reasoning & Self-Correction |
| Ramy | Game Engine & Human-in-the-Loop |
| Marwan | Application Engineering & Benchmarking |

## Project Structure

    EXIT404/
    ├── backend/
    │   ├── ingestion/
    │   ├── retrieval/
    │   ├── graph/
    │   ├── reasoning/
    │   ├── game_engine/
    │   ├── prompts/
    │   └── api/
    ├── data/
    ├── notebooks/
    ├── frontend/
    ├── evaluation/
    ├── tests/
    ├── docs/
    └── assets/

## Development Workflow

Each team member works on a dedicated feature branch.
Changes are integrated into the main branch through pull requests.

## Run the app with notebook data

1. Put the three datasets under `data/raw/` and run notebooks 04–06 to prepare
   the documents and the MuSiQue lookup.
2. With the project's Python environment active, start
   `python -m uvicorn app.main:app --port 8000`.
3. Open a room and select **Agent → Notebook data** to search the real evidence
   from a selected question or scenario. Game hints use the room's opened clues.

Notebook 06b verifies the local app integration. The original 07 and 08 at the
repository root are separate Colab/Groq demos with their own sample documents.

Notebook 13 measures the app's BM25 ranker. On 2,417 labeled MuSiQue development
questions with the correct candidate scope supplied, it measured 22.81%
precision@5 and 44.16% recall@5. That supports evidence browsing, with
substantial evidence still missed for automatic multi-hop answers.

The optional PEFT experiment runs with `python evaluation/musique_lora.py`.
On the same development split, the frozen MiniLM cross-encoder measured
31.70% precision@5 and 61.97% recall@5. Adding the experimental rank-8 LoRA
adapter reduced those to 30.63% and 59.62%. The live UI uses BM25.

## Project Status

Under development.

## Project Motto

Discover. Reason. Adapt. Escape.
