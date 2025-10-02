# models.py
from dataclasses import dataclass
from typing import Optional

@dataclass
class ManualChunk:
    text: str
    chunk_type: str
    section: str
    page_num: int
    priority: int
    chunk_id: str
    alarm_code: Optional[str] = None
    image_path: Optional[str] = None
    parent_procedure: Optional[str] = None
    metadata: Optional[dict] = None

@dataclass
class SearchResult:
    chunk: ManualChunk
    score: float
    match_type: str
    final_score: float = 0.0