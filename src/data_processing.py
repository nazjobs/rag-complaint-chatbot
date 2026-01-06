import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# Ensure NLTK resources are available
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")
    nltk.download("wordnet")
    nltk.download("omw-1.4")


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        """
        Aggressive cleaning: removes PII, HTML, URLs, and special chars.
        """
        if not isinstance(text, str):
            return ""

        text = text.lower()
        # Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        # Remove PII (Phone-like, SSN-like, Email)
        text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)
        text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]", text)
        text = re.sub(r"\S+@\S+", "[EMAIL]", text)
        # Remove HTML tags (e.g., <br>)
        text = re.sub(r"<.*?>", "", text)
        # Remove special characters (keep only text and spaces)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def normalize_text(self, text):
        """
        Tokenizes and lemmatizes to reduce vocabulary size.
        """
        if not text:
            return ""

        # Simple split is faster than nltk tokenization for massive datasets
        tokens = text.split()

        # Keep only meaningful words (len > 2) and not stopwords
        clean_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                # Lemmatize verbs first (e.g., "complaining" -> "complain")
                lemma = self.lemmatizer.lemmatize(token, pos="v")
                clean_tokens.append(lemma)

        return " ".join(clean_tokens)


def load_and_process_data(input_path, output_path):
    print(f"🚀 Starting data processing pipeline...")
    print(f"Input: {input_path}")

    # Define exact mappings based on your dataset
    TARGET_PRODUCTS = [
        "Credit card",
        "Credit card or prepaid card",
        "Personal loan",
        "Savings account",
        "Checking or savings account",
        "Money transfer, virtual currency, or money service",
        "Money transfers",
    ]

    PRODUCT_MAP = {
        "Credit card": "Credit Card",
        "Credit card or prepaid card": "Credit Card",
        "Personal loan": "Personal Loan",
        "Savings account": "Savings Account",
        "Checking or savings account": "Savings Account",
        "Money transfer, virtual currency, or money service": "Money Transfers",
        "Money transfers": "Money Transfers",
    }

    processor = TextPreprocessor()
    chunk_size = 50000  # Safe size for 16GB RAM
    chunks = []

    # Columns to load (Memory optimization)
    use_cols = [
        "Product",
        "Consumer complaint narrative",
        "Issue",
        "Sub-issue",
        "Company",
        "State",
        "Date received",
        "Complaint ID",
    ]

    processed_count = 0

    try:
        # Read file in chunks
        reader = pd.read_csv(
            input_path, chunksize=chunk_size, usecols=use_cols, low_memory=False
        )

        for i, chunk in enumerate(reader):
            # 1. Filter Products
            chunk = chunk[chunk["Product"].isin(TARGET_PRODUCTS)].copy()

            # 2. Normalize Product Names
            chunk["Product"] = chunk["Product"].map(PRODUCT_MAP)

            # 3. Drop rows with no narrative (Critical for RAG)
            chunk.dropna(subset=["Consumer complaint narrative"], inplace=True)

            if not chunk.empty:
                # 4. Clean Text
                chunk["cleaned_text"] = chunk["Consumer complaint narrative"].apply(
                    processor.clean_text
                )

                # 5. Normalize (Lemmatize)
                chunk["normalized_text"] = chunk["cleaned_text"].apply(
                    processor.normalize_text
                )

                # 6. Remove rows that became empty after cleaning
                chunk = chunk[chunk["normalized_text"].str.len() > 10]

                chunks.append(chunk)
                processed_count += len(chunk)
                print(f"  ✓ Processed batch {i + 1} (Rows collected: {len(chunk)})")

    except Exception as e:
        print(f"❌ Error during processing: {e}")
        return

    if chunks:
        print("💾 Concatenating and saving...")
        df_final = pd.concat(chunks, ignore_index=True)

        # Create directory if not exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        df_final.to_csv(output_path, index=False)
        print(f"✅ Success! Saved {len(df_final)} rows to {output_path}")
        print("Sample data:")
        print(df_final[["Product", "normalized_text"]].head())
    else:
        print("⚠️ No data found matching criteria.")


if __name__ == "__main__":
    # Point to your raw file
    RAW_DATA = "data/raw/complaints.csv"
    PROCESSED_DATA = "data/processed/filtered_complaints.csv"

    if os.path.exists(RAW_DATA):
        load_and_process_data(RAW_DATA, PROCESSED_DATA)
    else:
        print(f"❌ File not found: {RAW_DATA}")
