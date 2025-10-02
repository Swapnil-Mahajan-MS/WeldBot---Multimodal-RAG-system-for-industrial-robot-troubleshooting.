# chunker.py
import re
from typing import List, Dict
from models import ManualChunk
from utils import generate_chunk_id, extract_alarm_codes

class SemanticChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.section_patterns = [
            r'\n\d+\.\d+\.\d+\s+[A-Z][^\n]+',
            r'\n\d+\.\d+\s+[A-Z][^\n]+',
            r'Procedure[:\s]',
            r'Table\s+\d+',
            r'Fig\.?\s+\d+',
            r'WARNING|CAUTION|DANGER',
            r'(?:SRVO|MOTN|SYS|PRIO|SVGN|SRDY|SYST)-\d{3}',
        ]
    
    def chunk_text(self, text: str, page_num: int) -> List[Dict]:
        if not text:
            return []
        
        boundaries = self._find_boundaries(text)
        sections = []
        
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            chunk_text = text[start:end].strip()
            
            if len(chunk_text) > 50:
                sections.append({
                    'text': chunk_text,
                    'start_pos': start,
                    'page_num': page_num
                })
        
        if not sections and len(text) > 50:
            sections = self._sliding_window_chunk(text, page_num)
        
        return sections
    
    def _find_boundaries(self, text: str) -> List[int]:
        boundaries = {0}
        for pattern in self.section_patterns:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.add(match.start())
        boundaries.add(len(text))
        return sorted(boundaries)
    
    def _sliding_window_chunk(self, text: str, page_num: int) -> List[Dict]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    'text': chunk_text,
                    'start_pos': start,
                    'page_num': page_num
                })
            start += (self.chunk_size - self.overlap)
        return chunks

class ContentClassifier:
    def __init__(self):
        self.patterns = {
            'alarm_codes': r'((?:SRVO|MOTN|SYS|PRIO|SVGN|SRDY|SYST)-\d{3}|BZAL|BLAL|CKAL|RCAL)',
            'safety_warnings': r'(WARNING|CAUTION|DANGER)',
            'troubleshooting': r'(symptom|cause|measure|problem|trouble|remedy|action)',
            'maintenance': r'(maintenance|check|replace|lubricate|clean|inspect)',
            'procedures': r'(Procedure|Steps?|Follow|Perform|Execute)',
        }
    
    def classify(self, text: str) -> str:
        text_lower = text.lower()
        
        if re.search(self.patterns['alarm_codes'], text):
            return 'alarm'
        if re.search(self.patterns['safety_warnings'], text):
            return 'safety'
        if re.search(self.patterns['troubleshooting'], text_lower):
            return 'troubleshooting'
        if re.search(self.patterns['maintenance'], text_lower):
            return 'maintenance'
        if re.search(self.patterns['procedures'], text_lower):
            return 'procedure'
        
        return 'reference'
    
    def assign_priority(self, text: str, chunk_type: str) -> int:
        text_lower = text.lower()
        if chunk_type == 'safety' or 'emergency' in text_lower or 'danger' in text_lower:
            return 1
        if chunk_type in {'alarm', 'troubleshooting', 'procedure'}:
            return 2
        return 3
    
    def extract_section_name(self, text: str) -> str:
        match = re.search(r'^\s*(\d+(?:\.\d+){0,3}\s+[A-Z][^\n]{3,})', text, re.MULTILINE)
        if match:
            return match.group(1).strip()[:120]
        
        for line in text.splitlines()[:5]:
            stripped = line.strip()
            if 5 < len(stripped) < 100:
                return stripped
        
        return "General"

class ChunkBuilder:
    def __init__(self, classifier: ContentClassifier):
        self.classifier = classifier
    
    def build_chunk(self, section: Dict, images: List[str]) -> ManualChunk:
        text = section['text']
        chunk_type = self.classifier.classify(text)
        priority = self.classifier.assign_priority(text, chunk_type)
        alarm_codes = extract_alarm_codes(text)
        alarm_code = alarm_codes[0] if alarm_codes else None
        section_name = self.classifier.extract_section_name(text)
        chunk_id = generate_chunk_id(text, section['page_num'], section_name)
        
        return ManualChunk(
            text=text,
            chunk_type=chunk_type,
            section=section_name,
            page_num=section['page_num'],
            priority=priority,
            chunk_id=chunk_id,
            alarm_code=alarm_code,
            image_path=images[0] if images else None
        )