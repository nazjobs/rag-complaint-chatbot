import os
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


class RAGPipeline:
    def __init__(self):
        # Config
        self.VECTOR_STORE_PATH = "vector_store"
        self.MODEL_ID = "google/flan-t5-large"
        self.EMBEDDING_ID = "sentence-transformers/all-MiniLM-L6-v2"

        print("⚙️  Initializing RAG Pipeline...")
        self.vector_store = self._load_vector_store()
        self.llm = self._load_llm()
        print("✅ System Ready.")

    def _load_vector_store(self):
        if not os.path.exists(self.VECTOR_STORE_PATH):
            raise FileNotFoundError(
                f"❌ Vector Store not found at '{self.VECTOR_STORE_PATH}'. Run Task 2 first."
            )

        print("📂 Loading FAISS Index...")
        embeddings = HuggingFaceEmbeddings(model_name=self.EMBEDDING_ID)
        return FAISS.load_local(
            self.VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
        )

    def _load_llm(self):
        print(f"🤖 Loading LLM ({self.MODEL_ID})...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   Accelerator: {device.upper()}")

        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            self.MODEL_ID, device_map="auto" if device == "cuda" else None
        )

        return pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512,
            temperature=0.1,
            do_sample=True,
        )

    def query(self, question, k=5):
        docs = self.vector_store.similarity_search(question, k=k)
        context = "\n\n".join(
            [f"[Doc {i + 1}]: {d.page_content}" for i, d in enumerate(docs)]
        )

        prompt = f"""
        Role: Senior Financial Analyst.
        Task: Answer based ONLY on the context below.
        Constraint: If unknown, say "Insufficient information".
        
        Context:
        {context}
        
        Question: {question}
        
        Answer:
        """

        result = self.llm(prompt)
        return {"answer": result[0]["generated_text"], "source_documents": docs}
