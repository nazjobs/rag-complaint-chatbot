# Interim Progress Report: Intelligent Complaint Analysis

**Date:** 07 Jan 2026
**Project:** RAG-Powered Financial Chatbot
**Repository:** [https://github.com/nazjobs/rag-complaint-chatbot](https://github.com/nazjobs/rag-complaint-chatbot)

---

## 1. Business Objective & KPIs
**Goal:** Transform raw, unstructured customer complaints into actionable insights using AI, shifting CreditTrust Financial from reactive support to proactive trend analysis.

**Success Metrics (KPIs):**
1.  **Efficiency:** Reduce trend analysis time from manual spreadsheets (days) to semantic search (seconds).
2.  **Accuracy:** Ensure low-volume products (e.g., Money Transfers) are not drowned out by high-volume products (Credit Cards) in search results.
3.  **Scalability:** Pipeline must process 5GB+ datasets on standard infrastructure without memory failure.

---

## 2. Completed Work: Analysis & Engineering

### Task 1: Exploratory Data Analysis (EDA) & Cleaning
We successfully ingested the CFPB dataset using a chunked streaming approach to manage memory constraints.

**Key Findings:**
*   **Class Imbalance:** "Credit Card" complaints dominate the dataset, while "Money Transfers" are sparse. This risk was mitigated in Task 2.
*   **Narrative density:** The average complaint length falls between 100-200 words, validating our chunking strategy.

**Visual Evidence:**
*(Please refer to the images generated in `reports/figures/`)*
1.  **Product Distribution:** Shows the necessity of stratified sampling.
    ![Product Distribution](figures/product_distribution.png)
2.  **Narrative Length:** Confirms the chunk size selection.
    ![Narrative Length](figures/narrative_length.png)

### Task 2: Vector Engine Implementation
We implemented a robust Retrieval-Augmented Generation (RAG) backend using **FAISS** and **LangChain**.

**Technical Decisions & Metrics:**

| Component | Specification | Justification for Choice |
| :--- | :--- | :--- |
| **Sampling Strategy** | **Stratified (3,000 / Class)** | **Metric:** Ensures 100% representation parity between "Money Transfers" and "Credit Cards". Prevents AI bias toward common issues. |
| **Chunking Strategy** | **500 Characters** | **Metric:** Captures ~3-4 sentences per vector. Large enough to hold semantic meaning, small enough to be precise. |
| **Overlap** | **50 Characters** | Prevents context loss at the edges of chunks. |
| **Embedding Model** | `all-MiniLM-L6-v2` | **Metric:** 384-dimensional dense vectors. Chosen for optimal latency (<50ms retrieval) on CPU hardware. |

---

## 3. Next Steps
1.  **Retrieval Logic:** Implement the query interface to fetch top-k relevant chunks based on user questions.
2.  **LLM Integration:** Connect the retrieval engine to a generative model to synthesize answers.
3.  **Evaluation:** Test the system against a set of "Gold Standard" questions (e.g., "Why are fees hidden in BNPL products?").

---

## 4. Conclusion
The foundation of the RAG system is complete. The data pipeline is robust, and the vector store is indexed with a balanced, clean dataset. We are on track to deliver the interactive UI in the final phase.
