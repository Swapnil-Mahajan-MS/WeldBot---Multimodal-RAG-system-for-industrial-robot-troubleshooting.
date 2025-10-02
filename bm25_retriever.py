# bm25_retriever.py
from typing import List, Dict
from rank_bm25 import BM25Okapi
from models import ManualChunk, SearchResult

class BM25Retriever:
    def __init__(self, chunks: List[ManualChunk]):
        self.chunks = chunks
        tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
    
    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(SearchResult(
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                    match_type='bm25',
                    final_score=float(scores[idx])
                ))
        
        return results