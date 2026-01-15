import pandas as pd
import time
import os
from src.rag_pipeline import RAGPipeline


def run_evaluation():
    rag = RAGPipeline()

    questions = [
        "Why are customers complaining about Credit Cards?",
        "What happens when a money transfer fails?",
        "Are there hidden fees in Savings Accounts?",
        "How do customers describe customer service?",
        "What are the common issues with loans?",
    ]

    results = []
    print("\n🧪 Starting Evaluation...")

    for q in questions:
        start = time.time()
        output = rag.query(q)
        latency = time.time() - start

        top_doc = output["source_documents"][0]
        snippet = top_doc.page_content[:150].replace("\n", " ") + "..."
        source_id = top_doc.metadata.get("complaint_id", "N/A")

        results.append(
            {
                "Question": q,
                "Answer": output["answer"],
                "Source_ID": source_id,
                "Evidence": snippet,
                "Latency (s)": round(latency, 2),
            }
        )
        print(f"  ✓ Processed: {q[:30]}...")

    os.makedirs("reports", exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv("reports/final_evaluation.csv", index=False)
    print("✅ Evaluation results saved to reports/final_evaluation.csv")


if __name__ == "__main__":
    run_evaluation()
