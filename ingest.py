import os
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def split_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def ingest_pdf(path):
    text = load_pdf(path)
    chunks = split_text(text)

    for chunk in chunks:
        supabase.table("documents").insert({
            "content": chunk,
            "embedding": model.encode(chunk).tolist()
        }).execute()

    print(f"✅ Загружено чанков: {len(chunks)}")

if __name__ == "__main__":
    ingest_pdf("document.pdf")
