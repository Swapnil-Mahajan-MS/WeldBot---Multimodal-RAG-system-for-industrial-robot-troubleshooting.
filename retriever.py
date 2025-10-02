# retriever.py
import re
from typing import List, Dict, Optional
from models import ManualChunk, SearchResult
from embedder import TextEmbedder, ImageEmbedder, Reranker
from indexer import FanucIndexBuilder
from bm25_retriever import BM25Retriever
from utils import extract_alarm_codes, normalize_query
from config import Config
import faiss

class HybridRetriever:
    def __init__(
        self,
        chunks: List[ManualChunk],
        config: Config,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder,
        reranker: Optional[Reranker] = None
    ):
        self.chunks = chunks
        self.config = config
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.reranker = reranker
        
        builder = FanucIndexBuilder(text_embedder, image_embedder)
        self.text_index = builder.build_text_index(chunks)
        self.image_index, self.image_chunks = builder.build_image_index(chunks)
        self.alarm_index = builder.build_alarm_index(chunks)
        
        if config.use_hybrid_search:
            self.bm25_retriever = BM25Retriever(chunks)
        else:
            self.bm25_retriever = None
    
    def search(self, query: str, image_path: Optional[str] = None, top_k: int = 5) -> List[SearchResult]:
        normalized_query = normalize_query(query)
        results = []
        
        alarm_results = self._search_alarms(query)
        results.extend(alarm_results)
        
        if self.config.use_hybrid_search and self.bm25_retriever:
            bm25_results = self.bm25_retriever.search(normalized_query, top_k=self.config.rerank_top_k)
            results.extend(bm25_results)
        
        dense_results = self._search_dense(normalized_query, top_k=self.config.rerank_top_k)
        results.extend(dense_results)
        
        if image_path and self.image_index is not None:
            image_results = self._search_images(image_path, top_k=max(1, top_k // 2))
            results.extend(image_results)
        
        results = self._deduplicate(results)
        
        if self.config.use_reranker and self.reranker and len(results) > top_k:
            results = self.reranker.rerank(query, results, top_k=top_k)
        else:
            results = self._score_and_rank(results)[:top_k]
        
        return results
    
    def _search_alarms(self, query: str) -> List[SearchResult]:
        results = []
        alarm_codes = extract_alarm_codes(query)
        
        for code in alarm_codes:
            if code in self.alarm_index:
                chunk = self.alarm_index[code]
                results.append(SearchResult(
                    chunk=chunk,
                    score=1.0,
                    match_type='alarm_exact',
                    final_score=1.0
                ))
        
        return results
    
    def _search_dense(self, query: str, top_k: int) -> List[SearchResult]:
        query_embedding = self.text_embedder.encode([query])
        scores, indices = self.text_index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append(SearchResult(
                    chunk=self.chunks[idx],
                    score=float(score),
                    match_type='dense_similarity',
                    final_score=float(score)
                ))
        
        return results
    
    def _search_images(self, image_path: str, top_k: int) -> List[SearchResult]:
        if self.image_index is None:
            return []
        
        try:
            query_embedding = self.image_embedder.encode_image(image_path)
            query_embedding = query_embedding.reshape(1, -1)
            faiss.normalize_L2(query_embedding)
            
            scores, indices = self.image_index.search(query_embedding, top_k)
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.image_chunks):
                    results.append(SearchResult(
                        chunk=self.image_chunks[idx],
                        score=float(score),
                        match_type='image_similarity',
                        final_score=float(score)
                    ))
            
            return results
        except Exception:
            return []
    
    def _deduplicate(self, results: List[SearchResult]) -> List[SearchResult]:
        seen = set()
        unique = []
        
        for result in results:
            if result.chunk.chunk_id not in seen:
                seen.add(result.chunk.chunk_id)
                unique.append(result)
        
        return unique
    
    def _score_and_rank(self, results: List[SearchResult]) -> List[SearchResult]:
        priority_boost = {1: 0.3, 2: 0.1, 3: 0.0}
        match_boost = {
            'alarm_exact': 0.5,
            'bm25': 0.2,
            'dense_similarity': 0.1,
            'image_similarity': 0.1
        }
        
        for result in results:
            base_score = result.score
            p_boost = priority_boost.get(result.chunk.priority, 0.0)
            m_boost = match_boost.get(result.match_type, 0.0)
            result.final_score = base_score + p_boost + m_boost
        
        results.sort(key=lambda x: x.final_score, reverse=True)
        
        safety_chunk = next((r for r in results[:10] if r.chunk.chunk_type == 'safety'), None)
        if safety_chunk and safety_chunk not in results[:3]:
            results.remove(safety_chunk)
            results.insert(0, safety_chunk)
        
        return results