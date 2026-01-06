# Intelligent Complaint Analysis Chatbot (RAG)

An AI-powered Retrieval-Augmented Generation (RAG) system designed to analyze financial customer complaints. This tool empowers Product and Compliance teams to query unstructured narrative data using natural language, identifying trends in minutes rather than days.

## 🚀 Key Features
*   **Data Pipeline:** Efficient processing of large-scale CFPB datasets (5GB+) on standard hardware.
*   **Vector Search:** Stratified FAISS index ensuring balanced retrieval across product categories.
*   **Privacy First:** Automated PII redaction (SSN, Phone, Email) during ingestion.

## 📂 Project Structure
```text
rag-complaint-chatbot/
├── data/                   # Raw and processed datasets (Git-ignored)
├── notebooks/              # EDA and Visualization (Task 1)
├── src/                    # Modular Source Code
│   ├── data_processing.py  # ETL Pipeline & Cleaning
│   └── rag_build.py        # Vector Store Construction (Task 2)
├── vector_store/           # FAISS Index Artifacts
└── reports/                # Interim Reports and Figures
```

## 🛠️ Quick Start

**1. Clone the repo**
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

**3. Run Pipeline**
```bash
# Process Data (Task 1)
python src/data_processing.py

# Build Vector Index (Task 2)
python src/rag_build.py
```

## 📊 Status
*   [x] **Task 1:** EDA & Preprocessing (Completed)
*   [x] **Task 2:** Chunking & Vector Store (Completed)
*   [ ] **Task 3:** RAG Logic & Evaluation (In Progress)
*   [ ] **Task 4:** Gradio UI (Pending)
