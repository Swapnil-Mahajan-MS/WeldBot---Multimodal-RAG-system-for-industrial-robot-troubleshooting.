# embedder.py
import numpy as np
import torch
from typing import List, TYPE_CHECKING
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import faiss

if TYPE_CHECKING:
    from models import SearchResult

class TextEmbedder:
    def __init__(self, model_name: str = 'all-mpnet-base-v2'):
        self.model = SentenceTransformer(model_name)
    
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        faiss.normalize_L2(embeddings)
        return embeddings.astype('float32')

class ImageEmbedder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True)
        self.processor = CLIPProcessor.from_pretrained(model_name)
    
    def encode_image(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            features = self.model.get_image_features(**inputs).cpu().numpy()[0]
        return features.astype('float32')
    
    def encode_images(self, image_paths: List[str]) -> np.ndarray:
        embeddings = []
        for path in image_paths:
            try:
                emb = self.encode_image(path)
                embeddings.append(emb)
            except Exception:
                continue
        if embeddings:
            emb_array = np.vstack(embeddings)
            faiss.normalize_L2(emb_array)
            return emb_array
        return np.array([])

class Reranker:
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)
    
    def rerank(self, query: str, results: List['SearchResult'], top_k: int = 5) -> List['SearchResult']:
        if not results:
            return []
        
        pairs = [(query, result.chunk.text) for result in results]
        scores = self.model.predict(pairs)
        
        for result, score in zip(results, scores):
            result.final_score = float(score)
        
        results.sort(key=lambda x: x.final_score, reverse=True)
        return results[:top_k]