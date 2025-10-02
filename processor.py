# processor.py
from typing import List
import fitz
from models import ManualChunk
from ocr_handler import OCRHandler
from image_extractor import ImageExtractor
from chunker import SemanticChunker, ContentClassifier, ChunkBuilder
from config import Config

class FanucManualProcessor:
    def __init__(self, config: Config):
        self.config = config
        self.ocr_handler = OCRHandler(dpi=config.ocr_dpi)
        self.image_extractor = ImageExtractor(dpi=config.image_dpi)
        self.chunker = SemanticChunker(
            chunk_size=config.chunk_size,
            overlap=config.chunk_overlap
        )
        self.classifier = ContentClassifier()
        self.chunk_builder = ChunkBuilder(self.classifier)
    
    def extract_manual_content(self, pdf_path: str) -> List[ManualChunk]:
        doc = fitz.open(pdf_path)
        chunks = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = self.ocr_handler.extract_text(page, page_num)
            images = self.image_extractor.extract_from_page(doc, page, page_num)
            sections = self.chunker.chunk_text(text, page_num)
            
            for section in sections:
                chunk = self.chunk_builder.build_chunk(section, images)
                chunks.append(chunk)
        
        doc.close()
        self.ocr_handler.clear_cache()
        return chunks