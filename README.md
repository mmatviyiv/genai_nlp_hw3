# ZNO AI Solver

## Overview
This project aims to build an AI system capable of solving Ukrainian External Independent Evaluation (ZNO) questions in History of Ukraine, Ukrainian Language, and Literature.
The solution utilizes a **Retrieval-Augmented Generation (RAG)** approach combined with **Supervised Fine-Tuning (SFT)** of the **Gemma 2 9B** Large Language Model.

The core idea is to teach the model not just to memorize facts, but to reason through questions using provided context from exam preparation textbooks.

## File structure

```
.
├── chroma_db/                  # Persisted local vector database
├── data/                       # Raw datasets and source textbooks
│   ├── zno.train.jsonl         # Training questions
│   ├── zno.test.jsonl          # Test questions for submission
│   ├── zno_synthetic_cot.jsonl # Generated CoT training data
│   ├── submission.csv          # Final Kaggle submission file
│   └── *.pdf                   # Source textbooks (History, Language, Literature)
├── marker_output/              # Intermediate markdown files from PDF parsing
├── models/                     # Saved fine-tuned LoRA adapters
├── 1_baseline.ipynb            # Initial evaluation of the base model (no fine-tuning/RAG)
├── 2_vectoring.ipynb           # PDF processing, chunking, and ChromaDB creation
├── 3_dataset.ipynb             # Synthetic CoT dataset generation using GPT 4o-mini
├── 4_finetune.ipynb            # QLoRA SFT training of Gemma 2 9B
└── 5_inference.ipynb           # Final RAG + SFT inference pipeline for submission
```

## Solution approach

### 1. Baseline evaluation
Initially, I evaluated the raw Gemma 2 models to establish a baseline:
- **Gemma 2 9B**: Achieved a score of **0.466** on the leaderboard
- **Gemma 2 27B**: Achieved a significantly higher score of **0.551**

While the 27B model demonstrated superior knowledge, fine-tuning such a large model requires resources beyond my constraints. So I selected the **9B model** for optimization, setting a challenge: to match or exceed the performance of the 27B model through efficient fine-tuning and some other tricks

### 2. RAG & Knowledge distillation (synthetic context)
Since the training dataset is pretty small (~3k samples), it is insufficient for the model to "learn" complex subjects like history or literature from scratch.
Instead I decided to use a RAG approach: fine-tuning the model to *reason* based on retrieved data rather than memorizing facts

I found and parsed a few ZNO preparation textbooks and put them into a vector database.

Then using **GPT 4o-mini** API generated a synthetic dataset containing:
- **Synthetic context**: Simulated context related to the question
- **Chain-of-Thought**: Step-by-step reasoning logic

This distillation approach improved the score to **0.495**

### 3. Optimization: training on real RAG context
The previous synthetic approach had a few problems:
- GPT 4o-mini sometimes generated illogical or "leaky" context which contained the question itself
- There was a visible domain gap: the "perfect" synthetic context during training differed significantly from the "noisy" real-world retrieval during inference

So to fix this I refined the data generation pipeline:
- retrieve the **actual context** from the vector database for each training question (like in the real inference)
- fed this real context to 4o-mini and asked to generate **only the reasoning process (aka thinking)** based on provided chunks

That approach helped the model to filter out irrelevant noise and extract answers from imperfect data way better. The final submission score jumped to **0.528**, significantly closing the gap with the 27B baseline.

## Possible improvements
The most significant improvement would likely come from an **Agentic RAG** approach.
An agent could analyze retrieval results and iteratively rephrase queries until it finds the necessary information to answer the question.

Fine-tuning the model for such multi-step interaction with the database and result analysis would be ideal. However, since this requires significantly more resources for dataset generation (simulating various action paths) and would require way longer context window, which as result would dramatically increase the totalinference time.

So I decided to stick with the current solution, which got pretty good results for such a small model to be honest.
