# rag_system.py
from typing import List, Dict, Optional
from models import ManualChunk, SearchResult
from processor import FanucManualProcessor
from embedder import TextEmbedder, ImageEmbedder, Reranker
from retriever import HybridRetriever
from answer_generator_ollama import OllamaAnswerGenerator  # NEW
from config import Config

class FanucRAGSystem:
    def __init__(self, config: Config):
        self.config = config
        self.chunks = []
        
        self.text_embedder = TextEmbedder(config.text_encoder_model)
        self.image_embedder = ImageEmbedder(config.clip_model_name)
        
        self.reranker = None
        if config.use_reranker:
            self.reranker = Reranker(config.reranker_model)
        
        self.retriever = None
        
        # Use Ollama for answer generation
        if config.use_ollama:
            print("Using Ollama (Mistral-7B) for answer generation - FREE & LOCAL")
            self.answer_generator = OllamaAnswerGenerator(config)
        else:
            # Fallback to Gemini if needed
            from answer_generator import AnswerGenerator
            print("Using Gemini for answer generation")
            self.answer_generator = AnswerGenerator(config)
    
    def process_manual(self, pdf_path: str):
        processor = FanucManualProcessor(self.config)
        print(f"Processing manual: {pdf_path}")
        self.chunks = processor.extract_manual_content(pdf_path)
        print(f"Extracted {len(self.chunks)} chunks")
        
        print("Building search indices...")
        self.retriever = HybridRetriever(
            self.chunks,
            self.config,
            self.text_embedder,
            self.image_embedder,
            self.reranker
        )
        print("System ready")
    
    def query(self, question: str, image_path: Optional[str] = None, top_k: int = None) -> Dict:
        if not self.retriever:
            raise ValueError("No manual has been processed. Call process_manual first.")
        
        k = top_k or self.config.top_k
        
        results = self.retriever.search(question, image_path, k)
        answer = self.answer_generator.generate_answer(question, results)
        
        return {
            'answer': answer,
            'sources': [
                {
                    'chunk_id': r.chunk.chunk_id,
                    'text': r.chunk.text[:200] + "...",
                    'page': r.chunk.page_num,
                    'section': r.chunk.section,
                    'type': r.chunk.chunk_type,
                    'alarm_code': r.chunk.alarm_code,
                    'score': r.final_score
                }
                for r in results
            ],
            'total_chunks': len(self.chunks)
        }