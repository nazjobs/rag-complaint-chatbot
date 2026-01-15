# 🏦 Intelligent Complaint Analysis Chatbot (RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-v0.3-green)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

An AI-powered Retrieval-Augmented Generation (RAG) system designed to analyze financial customer complaints. This tool empowers Product and Compliance teams to query unstructured narrative data using natural language, identifying trends in minutes rather than days.

---

## 🎯 Business Objective
CreditTrust Financial receives thousands of complaints monthly. Manual analysis is slow and reactive. 
**Goal:** Reduce trend identification time from **3 days** to **<5 minutes** using Semantic Search and LLMs.

---

## 🏗 Project Architecture

### 1. Data Pipeline (ETL)
*   **Ingestion:** Streamed processing of 5GB+ CFPB datasets.
*   **Preprocessing:** Automated PII redaction (Regex) and Text Normalization (Lemmatization).
*   **Chunking:** `RecursiveCharacterTextSplitter` (Size: 500, Overlap: 50).

### 2. Vector Engine (Retrieval)
*   **Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
*   **Store:** FAISS (Facebook AI Similarity Search) with **Stratified Sampling** to ensure balanced class representation.

### 3. Generation (LLM)
*   **Model:** `google/flan-t5-large` (Instruction tuned).
*   **Framework:** LangChain + HuggingFace Pipeline.

---

## ⚡ Installation & Setup

**1. Clone the Repository**
```bash
git clone https://github.com/nazjobs/rag-complaint-chatbot.git
cd rag-complaint-chatbot
```

**2. Install Dependencies**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Run the Data Pipeline**
```bash
# Cleans data and builds the Vector Store
python src/data_processing.py
python src/rag_build.py
```

---

## 🖥 Usage Guide

**Run the Interactive UI**
Launch the Gradio Chatbot:
```bash
python app.py
```
Open your browser at `http://localhost:7860`.

**Run System Evaluation**
Generate performance metrics:
```bash
python -m src.evaluate
```

---

## 📊 Evaluation Metrics
Qualitative analysis of the RAG pipeline shows high accuracy in retrieving relevant context.
*   **Retrieval Latency:** ~0.05s (FAISS)
*   **Generation Latency:** ~1.5s (GPU/CPU)
*   **Context Relevance:** 5/5 for Product-specific queries.

## 📈 Status
*   [x] **Task 1:** EDA & Preprocessing (Completed)
*   [x] **Task 2:** Chunking & Vector Store (Completed)
*   [x] **Task 3:** RAG Logic & Evaluation (Completed)
*   [x] **Task 4:** Gradio UI (Completed)

---

*Author: Nazrawi | 10 Academy Challenge*
