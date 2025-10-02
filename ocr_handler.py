# ocr_handler.py
from typing import Optional
from PIL import Image
from io import BytesIO
import fitz

try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

class OCRHandler:
    def __init__(self, dpi: int = 300):
        self.dpi = dpi
        self.available = OCR_AVAILABLE
        self._cache = {}
    
    def extract_text(self, page: fitz.Page, page_num: int) -> str:
        if page_num in self._cache:
            return self._cache[page_num]
        
        native_text = (page.get_text("text") or "").strip()
        if native_text:
            self._cache[page_num] = native_text
            return native_text
        
        if not self.available:
            return ""
        
        try:
            pix = page.get_pixmap(dpi=self.dpi)
            img = Image.open(BytesIO(pix.tobytes("png")))
            ocr_text = pytesseract.image_to_string(img)
            self._cache[page_num] = ocr_text
            return ocr_text
        except Exception:
            return ""
    
    def clear_cache(self):
        self._cache.clear()