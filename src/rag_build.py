import pandas as pd
import os
import gc
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# --- CONFIGURATION (EXPLICIT PARAMETERS) ---
# Defined as constants to meet "Code Best Practices"
INPUT_FILE = "data/processed/filtered_complaints.csv"
OUTPUT_DIR = "vector_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Stratified Sampling: 3,000 per class * 5 classes = 15,000 Total Complaints
SAMPLES_PER_CLASS = 3000

# Chunking Strategy: Optimized for context retention
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def build_vector_store():
    # 1. Validation
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found.")
        return

    # 2. Load Data
    print("📥 Loading dataset...")
    df = pd.read_csv(INPUT_FILE)
    print(f"   Total rows loaded: {len(df)}")

    # 3. Stratified Sampling
    print(f"⚖️  Performing stratified sampling ({SAMPLES_PER_CLASS} per product)...")

    def sampler(group):
        # Return N random rows, or all rows if group is small
        return group.sample(min(len(group), SAMPLES_PER_CLASS), random_state=42)

    df_sample = df.groupby("Product", group_keys=False).apply(sampler)
    print(f"   Final Sample Size: {len(df_sample)}")
    print(df_sample["Product"].value_counts())

    # Memory Cleanup
    del df
    gc.collect()

    # 4. Chunking
    print("✂️  Chunking text narratives...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    documents = []

    for idx, row in df_sample.iterrows():
        text = str(row["normalized_text"])
        if len(text) < 10:
            continue

        chunks = text_splitter.split_text(text)

        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk,
                metadata={
                    "complaint_id": row["Complaint ID"],
                    "product": row["Product"],
                    "date": row["Date received"],
                    "chunk_index": i,
                },
            )
            documents.append(doc)

    print(f"   Total vector chunks to index: {len(documents)}")

    # 5. Embedding & Indexing
    print(f"🧠 Loading Embedding Model ({MODEL_NAME})...")
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)

    print("🚀 Creating FAISS Index...")
    vector_store = FAISS.from_documents(documents, embeddings)

    # 6. Saving
    print(f"💾 Saving to {OUTPUT_DIR}...")
    vector_store.save_local(OUTPUT_DIR)
    print("✅ Task 2 Complete! Vector store ready.")


if __name__ == "__main__":
    build_vector_store()
