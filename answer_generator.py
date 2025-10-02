# answer_generator.py
import json
import os
from typing import List, Dict, Optional
from models import SearchResult
from utils import extract_numbered_steps, extract_safety_warnings
from config import Config

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    genai = None
    GEMINI_AVAILABLE = False

class AnswerGenerator:
    def __init__(self, config: Config):
        self.config = config
        self.gemini = None
        self.use_gemini = False
        
        if GEMINI_AVAILABLE and config.gemini_api_key:
            try:
                genai.configure(api_key=config.gemini_api_key)
                
                # Use the correct generation config
                generation_config = {
                    "temperature": config.gemini_temperature,
                    "top_p": 0.95,
                    "max_output_tokens": config.gemini_max_tokens,
                }
                
                self.gemini = genai.GenerativeModel(
                    model_name=config.gemini_model,
                    generation_config=generation_config
                )
                self.use_gemini = True
                print(f"Gemini initialized successfully with model: {config.gemini_model}")
            except Exception as e:
                print(f"Gemini initialization failed: {e}")
                self.use_gemini = False
    
    def generate_answer(self, query: str, results: List[SearchResult]) -> str:
        if not results:
            return ("I couldn't find specific information about that in the Fanuc manual. "
                    "Please try rephrasing your question or check if you're using the correct terminology.")
        
        if self.use_gemini and self.gemini:
            try:
                return self._generate_with_gemini(query, results)
            except Exception as e:
                print(f"Gemini generation failed: {e}, falling back to templates")
        
        return self._generate_with_templates(query, results)
    
    def _generate_with_gemini(self, query: str, results: List[SearchResult]) -> str:
        sources = []
        for i, result in enumerate(results[:5], 1):
            chunk = result.chunk
            sources.append({
                "id": f"S{i}",
                "page": chunk.page_num,
                "section": chunk.section,
                "type": chunk.chunk_type,
                "alarm_code": chunk.alarm_code or "",
                "text": chunk.text[:9000]
            })
        
        pages_set = sorted({s["page"] for s in sources})
        pages_hint = ", ".join(str(p) for p in pages_set)
        
        guidance = (
            "You are a Fanuc manual assistant. Answer ONLY using the provided 'sources'. "
            "Do not invent steps, values, pages, or alarms. If info is missing, say you don't know.\n\n"
            "Write an ELABORATE, DETAILED answer (roughly 400-700 words) in Markdown. "
            "Use clear section headings. Keep every claim grounded in the sources.\n\n"
            "Required structure (include only sections that make sense for the question):\n"
            "### Overview\n"
            "Give a multi-sentence explanation of what the user is asking about and why it matters operationally.\n\n"
            "### Controls & Signals\n"
            "List and briefly describe relevant controls (e.g., operator panel E-stop, teach pendant E-stop, external E-stop input), "
            "and how external inputs may be provided by peripherals.\n\n"
            "### Immediate Effects on the Robot\n"
            "Explain what immediately happens when the relevant control is activated (e.g., motion halt, servo de-energize), "
            "including any interlocks if present.\n\n"
            "### Step-by-Step Procedure\n"
            "Provide a numbered, actionable procedure tailored to the query. Keep steps concise and practical.\n\n"
            "### Reset & Recovery\n"
            "Explain how to clear the condition safely and restore normal operation, including any checks before restart.\n\n"
            "### Safety Cautions\n"
            "Surface any warnings or hazards that appear in the sources (use bullet points starting with warning symbol).\n\n"
            "### Cross-References\n"
            "Point to the relevant sections by name if present in sources.\n\n"
            f"At the end, output exactly: 'Pages: <comma-separated page numbers actually used>'. Available pages: {pages_hint}\n"
            "Never cite pages not present in sources. Be concise but thorough. Use only the information contained in 'sources'."
        )
        
        prompt = f"""{guidance}

Query: {query}

Answer type hint: {self._determine_answer_type(query, results)}

sources = {json.dumps(sources, ensure_ascii=False)}"""
        
        response = self.gemini.generate_content(prompt)
        text = response.text if hasattr(response, 'text') else None
        
        if not text:
            return self._generate_with_templates(query, results)
        
        if "ⓘ Engine: Gemini" not in text:
            text += "\n\nⓘ Engine: Gemini"
        
        return text
    
    def _determine_answer_type(self, query: str, results: List[SearchResult]) -> str:
        query_lower = query.lower()
        top_chunk = results[0].chunk if results else None
        
        if any(word in query_lower for word in ['how to', 'procedure', 'steps']):
            return 'procedure'
        elif any(word in query_lower for word in ['alarm', 'error', 'trouble']):
            return 'troubleshooting'
        elif any(word in query_lower for word in ['safety', 'warning', 'emergency']):
            return 'safety'
        elif any(word in query_lower for word in ['maintenance', 'check', 'replace']):
            return 'maintenance'
        elif top_chunk and top_chunk.alarm_code:
            return 'alarm_specific'
        else:
            return 'general'
    
    def _generate_with_templates(self, query: str, results: List[SearchResult]) -> str:
        answer_type = self._determine_answer_type(query, results)
        
        all_content = [r.chunk.text for r in results[:3]]
        pages = sorted({r.chunk.page_num for r in results[:3]})
        alarm_codes = list({r.chunk.alarm_code for r in results if r.chunk.alarm_code})
        
        generators = {
            'safety': self._generate_safety,
            'procedure': self._generate_procedure,
            'troubleshooting': self._generate_troubleshooting,
            'alarm_specific': self._generate_troubleshooting,
            'maintenance': self._generate_maintenance,
            'general': self._generate_general
        }
        
        generator = generators.get(answer_type, self._generate_general)
        return generator(query, all_content, pages, alarm_codes)
    
    def _generate_safety(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**SAFETY PROCEDURE:**\n\n"
        
        steps = []
        warnings = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
            warnings.extend(extract_safety_warnings(text))
        
        if "emergency stop" in query.lower():
            answer += "**Emergency Stop Procedure:**\n\n"
            if steps:
                answer += "**Steps to Follow:**\n"
                for i, step in enumerate(steps[:5], 1):
                    answer += f"{i}. {step}\n"
                answer += "\n"
            
            answer += "**Important Safety Notes:**\n"
            for warning in warnings[:3]:
                answer += f"⚠ {warning}\n"
            
            answer += "\n**Emergency Stop Activation:**\n"
            answer += "⚠ Press the red emergency stop button immediately\n"
            answer += "⚠ The robot will halt all motion instantly\n"
            answer += "⚠ All servo motors will be de-energized\n"
            answer += "⚠ Do not restart until the emergency condition is resolved\n\n"
        else:
            if warnings:
                answer += "**Critical Safety Warnings:**\n"
                for warning in warnings[:3]:
                    answer += f"⚠ {warning}\n"
                answer += "\n"
            
            if steps:
                answer += "**Safety Steps:**\n"
                for i, step in enumerate(steps[:5], 1):
                    answer += f"{i}. {step}\n"
                answer += "\n"
        
        answer += self._format_citations(pages, "safety procedures")
        return answer
    
    def _generate_procedure(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**PROCEDURE:**\n\n"
        
        steps = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
        
        if steps:
            answer += "**Step-by-Step Procedure:**\n"
            for i, step in enumerate(steps[:8], 1):
                answer += f"**{i}.** {step}\n\n"
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        if alarms:
            answer += f"**Related Alarm Codes:** {', '.join(alarms)}\n\n"
        
        answer += self._format_citations(pages, "detailed procedure")
        return answer
    
    def _generate_troubleshooting(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        if alarms:
            answer = f"**TROUBLESHOOTING ALARM {alarms[0]}:**\n\n"
        else:
            answer = "**TROUBLESHOOTING:**\n\n"
        
        steps = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
        
        if alarms:
            answer += f"**Alarm Code:** {', '.join(alarms)}\n\n"
        
        if steps:
            answer += "**Troubleshooting Steps:**\n"
            for i, step in enumerate(steps[:6], 1):
                answer += f"**{i}.** {step}\n\n"
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        answer += "**Additional Recommendations:**\n"
        answer += "⚠ Check all cable connections\n"
        answer += "⚠ Verify system power supply\n"
        answer += "⚠ Review recent changes to system configuration\n"
        answer += "⚠ Contact technical support if problem persists\n\n"
        
        answer += self._format_citations(pages, "troubleshooting information")
        return answer
    
    def _generate_maintenance(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**MAINTENANCE PROCEDURE:**\n\n"
        
        steps = []
        warnings = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
            warnings.extend(extract_safety_warnings(text))
        
        if warnings:
            answer += "**Safety Precautions:**\n"
            for warning in warnings[:3]:
                answer += f"⚠ {warning}\n"
            answer += "\n"
        
        if steps:
            answer += "**Maintenance Tasks:**\n"
            for i, step in enumerate(steps[:8], 1):
                answer += f"**{i}.** {step}\n\n"
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        answer += self._format_citations(pages, "maintenance procedures")
        return answer
    
    def _generate_general(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**INFORMATION:**\n\n"
        answer += f"{content[0][:600]}...\n\n"
        
        if alarms:
            answer += f"**Related Alarm Codes:** {', '.join(alarms)}\n\n"
        
        answer += self._format_citations(pages, "detailed information")
        return answer
    
    def _format_citations(self, pages: List[int], content_type: str) -> str:
        if not pages:
            return ""
        
        if len(pages) == 1:
            citation = f"**Complete {content_type} can be found on page {pages[0]}.**"
        elif len(pages) == 2:
            citation = f"**Complete {content_type} can be found on pages {pages[0]} and {pages[1]}.**"
        else:
            citation = f"**Complete {content_type} can be found on pages {', '.join(map(str, pages[:-1]))}, and {pages[-1]}.**"
        
        citation += " For additional context and diagrams, please refer to these sections in your manual."
        return citation