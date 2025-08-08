from fastapi import FastAPI, Body
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI(title="Embedding API", description="BAAI/bge-small-en-v1.5 Embedding API", version="1.0")

# Load model at startup
print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
print("Model loaded!")

class EmbedRequest(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Embedding API is running!"}

@app.post("/embed")
def embed(request: EmbedRequest):
    vector = model.encode([request.text])[0].tolist()
    return {"vector": vector, "dimension": len(vector)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
