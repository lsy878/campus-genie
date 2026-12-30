import re
from sentence_transformers import SentenceTransformer
import chromadb

VECTOR_DIR = "vector_store"
_TEMP_COLLECTION = "temp_upload"
_temp_model = None


def get_temp_model():
    global _temp_model
    if _temp_model is None:
        from src.ingest import MODEL_NAME
        _temp_model = SentenceTransformer(MODEL_NAME)
    return _temp_model


def get_client():
    return chromadb.PersistentClient(path=VECTOR_DIR)


def split_upload_text(text, chunk_size=300, overlap=50):
    """通用上传文档切分：按章节/编号切，长段再按长度滑窗"""
    text = text.strip()
    if not text:
        return []

    parts = re.split(r"\n(?=\s*\d+\.\s|[一二三四五六七八九十]+、)", text)
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= chunk_size:
            chunks.append(p)
        else:
            for i in range(0, len(p), chunk_size - overlap):
                chunks.append(p[i:i + chunk_size])
    return chunks


def build_temp_index(uploaded_file):
    """读取上传的 txt/md，通用切分、向量化，写入临时 collection"""
    text = uploaded_file.read().decode("utf-8", errors="ignore")
    filename = uploaded_file.name

    chunks = split_upload_text(text)
    if not chunks:
        chunks = [text]

    model = get_temp_model()
    embeddings = model.encode(chunks, normalize_embeddings=True).tolist()

    client = get_client()
    col = client.get_or_create_collection(_TEMP_COLLECTION)

    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])

    ids = [f"upload_{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename} for _ in chunks]

    col.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def retrieve_from_upload(query, top_k=5):
    client = get_client()
    col = client.get_or_create_collection(_TEMP_COLLECTION)

    if col.count() == 0:
        return []

    model = get_temp_model()
    query_embedding = model.encode([query], normalize_embeddings=True).tolist()
    results = col.query(query_embeddings=query_embedding, n_results=min(top_k, col.count()))

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {"text": d, "source": m.get("source", "upload"), "score": round(1 - dist, 4)}
        for d, m, dist in zip(docs, metadatas, distances)
    ]


def retrieve_with_upload(query, top_k=5):
    """优先检索上传文档，再补充原知识库检索结果"""
    from src.retriever import retrieve

    upload_chunks = retrieve_from_upload(query, top_k=top_k)
    base_chunks = retrieve(query, top_k=top_k)

    seen = set()
    merged = []
    for c in upload_chunks + base_chunks:
        key = c["text"].strip()[:80]
        if key in seen:
            continue
        seen.add(key)
        merged.append(c)
        if len(merged) >= top_k:
            break
    return merged