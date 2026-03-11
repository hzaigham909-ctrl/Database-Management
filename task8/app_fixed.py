"""
TASK 8: AI-POWERED SEMANTIC SEARCH
----------------------------------
Description: A high-performance similarity search system utilizing 
vector embeddings and the pgvector extension for PostgreSQL.

Features:
- Vectorization: Generates high-dimensional document embeddings using Sentence Transformers.
- Vector DB: Implementation of pgvector for efficient similarity storage.
- Search API: FastAPI endpoint for semantic querying (Cosine Similarity).
- Infrastructure: Integration of AI models with relational data.

Stack: Python, FastAPI, PostgreSQL (pgvector), Sentence-Transformers.
"""



# app_fixed.py
from fastapi import FastAPI
from pydantic import BaseModel
import psycopg2
from psycopg2.extensions import register_adapter, AsIs
from fastapi import FastAPI, HTTPException
from sentence_transformers import SentenceTransformer
import numpy as np

# ---------------- CONFIG ----------------
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 5433,
    "database": "vector_db",
    "user": "postgres",
    "password": "12345"
}

EMBED_DIM = 384

# ---------------- SETUP ----------------
app = FastAPI()
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to PostgreSQL
conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

# Register adapter to store numpy array as PostgreSQL vector
def adapt_numpy_array(numpy_array):
    return AsIs("'" + str(numpy_array.tolist()) + "'::vector")
register_adapter(np.ndarray, adapt_numpy_array)

# Create table if not exists
cur.execute(f"""
CREATE TABLE IF NOT EXISTS embeddings (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector({EMBED_DIM})
);
""")
conn.commit()

# ---------------- MODELS ----------------
class Query(BaseModel):
    query: str
    top_k: int = 3

# ---------------- FUNCTIONS ----------------
def generate_embedding(text: str):
    return np.array(model.encode(text))

def insert_document(content: str):
    embedding = generate_embedding(content)
    cur.execute(
        "INSERT INTO embeddings (content, embedding) VALUES (%s, %s);",
        (content, embedding)
    )
    conn.commit()

def search_similar(embedding, top_k=3):
    cur.execute(
        "SELECT content FROM embeddings ORDER BY embedding <=> %s LIMIT %s;",
        (embedding, top_k)
    )
    return [row[0] for row in cur.fetchall()]

# ---------------- API ROUTES ----------------
@app.post("/insert")
def insert(doc: Query):
    insert_document(doc.query)
    return {"message": "Document inserted successfully"}


@app.post("/search")
def search(query: Query):
    try:
        emb = generate_embedding(query.query)
        # Use 'with' to ensure the cursor closes after the request
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT content FROM embeddings ORDER BY embedding <=> %s LIMIT %s;",
                    (emb, query.top_k)
                )
                results = [row[0] for row in cur.fetchall()]
        return {"query": query.query, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "Vector Search API is running"}