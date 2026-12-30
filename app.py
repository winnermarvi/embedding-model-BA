import os

# must be set before importing fastembed
os.environ["HF_HOME"] = "/tmp/huggingface"

from functools import lru_cache
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from fastembed import TextEmbedding

app = FastAPI()

@lru_cache(maxsize=1)
def get_model():
    return TextEmbedding(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir="/tmp/model_cache",
    )

class Texts(BaseModel):
    texts: list[str]

@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/embed")
def embed(body: Texts, x_api_key: str = Header()):
    if x_api_key != os.environ.get("EMBED_API_KEY"):
        raise HTTPException(401)
    return {"embeddings": [v.tolist() for v in get_model().embed(body.texts)]}