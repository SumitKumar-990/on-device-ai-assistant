import os
import time
import psutil
import chromadb
import ollama
from pypdf import PdfReader

PDF_PATH = "syllabus.pdf"
MODEL_NAME = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1500       # characters per chunk (you can change this for Part B!)
CHUNK_OVERLAP = 150
TOP_K = 3              # number of passages to retrieve

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def build_index():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="syllabus_docs")

    if collection.count() > 0:
        print(f"Loaded existing database with {collection.count()} chunks.")
        return collection

    print("Reading PDF and building local search index (this takes ~1-2 minutes)...")
    reader = PdfReader(PDF_PATH)
    doc_id = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if len(text) < 50:
            continue

        start = 0
        while start < len(text):
            chunk = text[start:start + CHUNK_SIZE]
            emb = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"]
            collection.add(
                ids=[f"chunk_{doc_id}"],
                embeddings=[emb],
                documents=[chunk],
                metadatas=[{"page": page_num}]
            )
            doc_id += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP

    print(f"Done! Indexed {doc_id} chunks from {len(reader.pages)} pages.")
    return collection

def ask_question(collection, question):
    start_time = time.time()

    # 1. Embed the question and find top matching passages
    q_emb = ollama.embeddings(model=EMBED_MODEL, prompt=question)["embedding"]
    results = collection.query(query_embeddings=[q_emb], n_results=TOP_K)

    passages = results["documents"][0]
    metadatas = results["metadatas"][0]

    # 2. Build the context with page numbers
    context_text = ""
    for i, (p, m) in enumerate(zip(passages, metadatas), start=1):
        context_text += f"[Passage {i} | Page {m['page']}]: {p}\n\n"

    prompt = f"""You are a helpful academic assistant. Answer the user's question using ONLY the passages below.
If the answer is not in the passages, say: "I could not find this information in the provided document."
Always cite the Page number in your answer.

Passages:
{context_text}

Question: {question}
Answer:"""

    # 3. Ask the local LLM
    response = ollama.chat(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}])
    elapsed = time.time() - start_time
    mem_mb = get_memory_mb()

    return response["message"]["content"], metadatas, passages, elapsed, mem_mb

if __name__ == "__main__":
    col = build_index()
    print("\n--- On-Device AI Assistant Ready! Type 'exit' to quit. ---\n")
    while True:
        q = input("Ask a question: ").strip()
        if q.lower() == "exit":
            break
        if not q:
            continue
        answer, metas, passages, sec, mem = ask_question(col, q)
        pages = sorted(set(m["page"] for m in metas))
        print(f"\nAnswer:\n{answer}")
        print(f"\nSources used: Page(s) {pages}")
        print(f"Stats: {sec:.2f}s | Python RAM: {mem:.1f} MB\n")