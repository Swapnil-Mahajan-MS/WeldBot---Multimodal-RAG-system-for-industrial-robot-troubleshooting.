# image_extractor.py
import os
from typing import List
import fitz
from PIL import Image
from io import BytesIO

class ImageExtractor:
    def __init__(self, output_dir: str = "images", dpi: int = 200):
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)
    
    def extract_from_page(self, doc: fitz.Document, page: fitz.Page, page_num: int) -> List[str]:
        images = []
        
        for i, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            try:
                data = doc.extract_image(xref)
                path = os.path.join(self.output_dir, f"page_{page_num}_img_{i}.png")
                with open(path, "wb") as f:
                    f.write(data["image"])
                images.append(path)
            except Exception:
                continue
        
        if not images:
            try:
                pix = page.get_pixmap(dpi=self.dpi)
                path = os.path.join(self.output_dir, f"page_{page_num}_render.png")
                pix.save(path)
                images.append(path)
            except Exception:
                pass
        
        return images