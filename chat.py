import os
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer
import requests

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

model = SentenceTransformer("all-MiniLM-L6-v2")

def search(query):
    result = supabase.rpc(
        "match_documents",
        {
            "query_embedding": model.encode(query).tolist(),
            "match_threshold": 0.1,
            "match_count": 3
        }
    ).execute()

    return "\n".join([r["content"] for r in result.data]) if result.data else ""

def ask_llm(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma3:1b",
            "prompt": prompt,
            "stream": False
        }
    )
    data = r.json()
    return data.get("response", "Нет ответа")

print("🤖 RAG-чат по PDF (exit для выхода)\n")

while True:
    q = input("Вопрос: ")
    if q == "exit":
        break

    context = search(q)

    prompt = f"""
Ответь ТОЛЬКО по тексту ниже.
Если ответа нет — скажи: "В тексте нет информации".

Текст:
{context}

Вопрос:
{q}
"""
    print("\nОтвет:")
    print(ask_llm(prompt))
    print("-"*50)
