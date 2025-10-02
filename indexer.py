# indexer.py
import faiss
import os
from typing import List, Dict, Tuple, Optional
from models import ManualChunk
from embedder import TextEmbedder, ImageEmbedder

class FanucIndexBuilder:
    def __init__(self, text_embedder: TextEmbedder, image_embedder: ImageEmbedder):
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
    
    def build_text_index(self, chunks: List[ManualChunk]) -> faiss.Index:
        texts = [chunk.text for chunk in chunks]
        embeddings = self.text_embedder.encode(texts)
        
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index
    
    def build_image_index(self, chunks: List[ManualChunk]) -> Tuple[Optional[faiss.Index], List[ManualChunk]]:
        image_chunks = [ch for ch in chunks if ch.image_path and os.path.exists(ch.image_path)]
        
        if not image_chunks:
            return None, []
        
        image_paths = [ch.image_path for ch in image_chunks]
        embeddings = self.image_embedder.encode_images(image_paths)
        
        if len(embeddings) == 0:
            return None, []
        
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index, image_chunks
    
    def build_alarm_index(self, chunks: List[ManualChunk]) -> Dict[str, ManualChunk]:
        alarm_index = {}
        for chunk in chunks:
            if chunk.alarm_code and chunk.alarm_code not in alarm_index:
                alarm_index[chunk.alarm_code] = chunk
        return alarm_index