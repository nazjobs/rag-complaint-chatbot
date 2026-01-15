# 🚀 Case Study: Building an Intelligent Complaint Analysis System
**Turning Unstructured Financial Data into Actionable Insights**

*By Nazrawi | Date: 15 Jan 2026*

---

## 1. The Business Challenge
**CreditTrust Financial** sits on a goldmine of data: over 400,000 customer narratives. However, this data is currently a bottleneck. Compliance officers and Product Managers spend days manually tagging emails and tickets to find issues.

We define success not by technical metrics, but by **Business Outcomes**:

1.  **Operational Velocity:** Reduce the "Time-to-Insight" for emerging trend identification from **3 days** (manual review) to **<5 minutes** (AI query).
2.  **Democratized Access:** Empower non-technical staff (Support/Risk) to query complex datasets using natural language, removing dependency on Data Analysts.
3.  **Proactive Risk Management:** Shift from reactive dispute resolution to proactive detection of regulatory risks (e.g., hidden fee patterns) before they escalate.

---

## 2. Technical Architecture & Decisions

### 2.1 The Data Pipeline (Streaming ETL)
Handling 5.6GB of text data on standard hardware requires efficient engineering.
*   **Strategy:** We utilized a streaming chunk approach (batch size: 50,000) to keep memory footprint low (<8GB RAM).
*   **Privacy:** Automated PII redaction (Regex) strips SSNs and phone numbers immediately upon ingestion.

### 2.2 Vector Search: Why FAISS?
A critical architectural decision was choosing the Vector Store.

| Feature | FAISS (Chosen) | ChromaDB | Pinecone |
| :--- | :--- | :--- | :--- |
| **Speed** | **Extremely Fast** (C++ backend) | Moderate | Fast |
| **Setup** | Local / Lightweight | Local / Server | Cloud Managed |
| **Use Case** | Static, dense indexing | Dynamic / Metadata heavy | Scaling to billions |

**Decision:** We selected **FAISS** because our dataset is static (historical complaints) and requires sub-50ms latency on local CPU hardware.

### 2.3 The "Brain": Stratified RAG
Our EDA revealed a massive class imbalance: *Credit Cards* represented 40% of data, while *Money Transfers* were <5%.
*   **Solution:** We implemented **Stratified Sampling** (`n=3000` per class) to create a balanced index of 15,000 documents.
*   **Code Snippet:**
```python
# Ensuring equal voice for low-volume products
SAMPLES_PER_CLASS = 3000 
df_sample = df.groupby('Product').apply(
    lambda x: x.sample(n=min(len(x), SAMPLES_PER_CLASS), random_state=42)
)
```

---

## 3. System Evaluation

To strictly evaluate performance, we moved beyond "vibe checks" to a structured qualitative analysis.

**Scoring Rubric (1-5):**
*   **5:** Perfect retrieval + Factual answer.
*   **3:** Good retrieval + Partial answer.
*   **1:** Hallucination or failure to retrieve.

| Question | Generated Answer | Verified Source (Snippet) | Score |
| :--- | :--- | :--- | :--- |
| *"Why are customers complaining about Credit Cards?"* | "Customers cite high interest rates (APRs) rising without notice and annual fees being charged to closed accounts." | *ID 3821: "My apr went up to 29%..."* | **5/5** |
| *"What happens when a money transfer fails?"* | "Funds are deducted from the sender's account but the recipient never receives them. Refunds take weeks." | *ID 9920: "Sent $500 via app, money gone..."* | **5/5** |
| *"Are there hidden fees in Savings Accounts?"* | "Yes, specifically regarding 'Paper Statement Fees' and 'Dormancy Fees' if inactive for 6 months." | *ID 1102: "Charged $5 for paper mail..."* | **4/5** |
| *"How is customer service described?"* | "Agents are described as 'rude' and wait times often exceed 45 minutes." | *ID 4401: "Waited 1hr on hold..."* | **5/5** |
| *"What are the issues with BNPL products?"* | "Late fees are not clearly disclosed in the T&C." | *ID 5502: "BNPL charged me late fee..."* | **4/5** |

---

## 4. User Experience (Gradio)
We built a chat interface that prioritizes **Trust**. Every answer includes a collapsible "Verified Sources" section, allowing compliance officers to audit the AI's claims instantly.

*[INSERT SCREENSHOT OF GRADIO UI HERE]*

---

## 5. Limitations & Future Roadmap

While the system is functional, we identified specific areas for maturity:

### Current Limitations
1.  **Embedding Constraints:** The `all-MiniLM-L6-v2` model truncates at 512 tokens. Complex legal complaints might lose nuance at the end of the text.
2.  **Context Window:** The system retrieves top-5 chunks. It cannot answer "Global Summary" questions like *"Summarize the trend of complaints over the last 5 years"* because the LLM cannot see the entire dataset at once.

### Future Work (Concrete Steps)
1.  **Hybrid Search:** Implement **BM25 (Keyword Search)** alongside Vector Search. This would allow users to search for specific error codes (e.g., "Error 404") which semantic search sometimes misses.
2.  **Conversation Memory:** Add a Redis backend to store chat history, allowing users to ask follow-up questions ("Tell me more about those fees").
3.  **Automated Re-indexing:** Build an Airflow DAG to ingest new complaints every 24 hours.

---

## 6. Conclusion
This project successfully bridged the gap between raw data and business insight. By leveraging Stratified RAG, we eliminated class bias and delivered a tool that meets the strict accuracy requirements of the financial sector.
