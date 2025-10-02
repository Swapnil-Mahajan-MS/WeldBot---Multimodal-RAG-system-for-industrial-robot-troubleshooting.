# # config.py
# from dataclasses import dataclass
# from typing import Optional
# import os

# @dataclass
# class Config:
#     gemini_api_key: Optional[str] = None
#     gemini_model: str = "models/gemini-1.5-flash"  # FIXED: Use models/ prefix
#     gemini_temperature: float = 0.25
#     gemini_max_tokens: int = 3072
    
#     chunk_overlap: int = 100
#     chunk_size: int = 512
#     top_k: int = 5
#     rerank_top_k: int = 15
    
#     text_encoder_model: str = 'all-mpnet-base-v2'
#     clip_model_name: str = "openai/clip-vit-base-patch32"
#     reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    
#     ocr_dpi: int = 300
#     image_dpi: int = 200
    
#     use_hybrid_search: bool = True
#     use_reranker: bool = True
    
#     @classmethod
#     def from_env(cls):
#         return cls(
#             gemini_api_key="AIzaSyAePGbwWqckpgIJ64oS55jUSbdfYHkt0pY",
#             gemini_model=os.getenv("GEMINI_MODEL", "models/gemini-1.5-flash")  # FIXED
#         )

# config.py
from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class Config:
    # Ollama settings (free, local)
    use_ollama: bool = True
    ollama_model: str = "mistral"
    
    # Gemini settings (backup, if you want to keep it)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "models/gemini-1.5-flash"
    gemini_temperature: float = 0.25
    gemini_max_tokens: int = 3072
    
    # RAG settings
    chunk_overlap: int = 100
    chunk_size: int = 512
    top_k: int = 5
    rerank_top_k: int = 15
    
    # Model settings
    text_encoder_model: str = 'all-mpnet-base-v2'
    clip_model_name: str = "openai/clip-vit-base-patch32"
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    
    # Processing settings
    ocr_dpi: int = 300
    image_dpi: int = 200
    
    # Feature flags
    use_hybrid_search: bool = True
    use_reranker: bool = True
    
    @classmethod
    def from_env(cls):
        return cls(
            use_ollama=os.getenv("USE_OLLAMA", "true").lower() == "true",
            ollama_model=os.getenv("OLLAMA_MODEL", "mistral"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "models/gemini-1.5-flash")
        )