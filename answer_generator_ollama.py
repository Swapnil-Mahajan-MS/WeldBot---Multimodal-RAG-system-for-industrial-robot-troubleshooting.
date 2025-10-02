# answer_generator_ollama.py
import json
import requests
from typing import List, Dict
from models import SearchResult
from utils import extract_numbered_steps, extract_safety_warnings
from config import Config

class OllamaAnswerGenerator:
    def __init__(self, config: Config):
        self.config = config
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model = "mistral"
        
        # Test connection
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                print(f"✓ Ollama connected successfully")
                models = response.json().get('models', [])
                if any(m['name'].startswith('mistral') for m in models):
                    print(f"✓ Mistral model found and ready")
                else:
                    print(f"⚠ Mistral not found. Run: ollama pull mistral")
            else:
                print(f"⚠ Ollama not responding. Is it running?")
        except Exception as e:
            print(f"⚠ Could not connect to Ollama: {e}")
            print("  Make sure Ollama is installed and running")
    
    def generate_answer(self, query: str, results: List[SearchResult]) -> str:
        if not results:
            return ("I couldn't find specific information about that in the Fanuc manual. "
                    "Please try rephrasing your question or check if you're using the correct terminology.")
        
        try:
            return self._generate_with_ollama(query, results)
        except Exception as e:
            print(f"⚠ Ollama generation failed: {e}, falling back to templates")
            return self._generate_with_templates(query, results)
    
    def _generate_with_ollama(self, query: str, results: List[SearchResult]) -> str:
        # Prepare sources
        sources = []
        for i, result in enumerate(results[:5], 1):
            chunk = result.chunk
            sources.append({
                "id": f"S{i}",
                "page": chunk.page_num,
                "section": chunk.section,
                "type": chunk.chunk_type,
                "alarm_code": chunk.alarm_code or "",
                "text": chunk.text[:8000]  # Limit context size
            })
        
        pages_set = sorted({s["page"] for s in sources})
        pages_hint = ", ".join(str(p) for p in pages_set)
        
        # Create prompt
        prompt = self._create_prompt(query, sources, pages_hint)
        
        # Call Ollama API
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 1024
            }
        }
        
        response = requests.post(self.ollama_url, json=payload, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            answer = result.get('response', '').strip()
            
            if answer:
                # Add source indicator
                if "ⓘ Engine:" not in answer:
                    answer += "\n\nⓘ Engine: Mistral-7B (Local)"
                return answer
        
        # Fallback to templates if Ollama fails
        return self._generate_with_templates(query, results)
    
    def _create_prompt(self, query: str, sources: List[Dict], pages_hint: str) -> str:
        answer_type = self._determine_answer_type(query, sources)
        
        prompt = f"""You are a technical manual assistant for Fanuc robotics. Answer the user's question using ONLY the provided source documents. Do not make up information.

User Question: {query}

Answer Type: {answer_type}

Source Documents:
{json.dumps(sources, indent=2, ensure_ascii=False)}

Instructions:
1. Provide a detailed, professional answer (300-500 words)
2. Use ONLY information from the sources above
3. If the question is about:
   - Alarms: Explain the alarm code, causes, and troubleshooting steps
   - Procedures: List step-by-step instructions clearly
   - Safety: Highlight warnings and safety precautions
   - Maintenance: Detail the maintenance tasks and schedule
4. Use markdown formatting with headers and bullet points
5. At the end, cite pages like: "**Reference: Pages {pages_hint}**"
6. If information is incomplete, say so honestly

Answer:"""
        
        return prompt
    
    def _determine_answer_type(self, query: str, sources: List[Dict]) -> str:
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['how to', 'procedure', 'steps']):
            return 'procedure'
        elif any(word in query_lower for word in ['alarm', 'error', 'trouble', 'srvo', 'motn']):
            return 'troubleshooting'
        elif any(word in query_lower for word in ['safety', 'warning', 'emergency', 'danger']):
            return 'safety'
        elif any(word in query_lower for word in ['maintenance', 'check', 'replace', 'inspect']):
            return 'maintenance'
        elif sources and sources[0].get('alarm_code'):
            return 'alarm_specific'
        else:
            return 'general'
    
    def _generate_with_templates(self, query: str, results: List[SearchResult]) -> str:
        """Fallback template-based generation"""
        answer_type = self._determine_answer_type(query, [])
        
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
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        answer += self._format_citations(pages, "safety procedures")
        return answer
    
    def _generate_procedure(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**PROCEDURE:**\n\n"
        
        steps = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
        
        if steps:
            answer += "**Step-by-Step:**\n"
            for i, step in enumerate(steps[:8], 1):
                answer += f"**{i}.** {step}\n\n"
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        if alarms:
            answer += f"**Related Alarms:** {', '.join(alarms)}\n\n"
        
        answer += self._format_citations(pages, "procedure details")
        return answer
    
    def _generate_troubleshooting(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        if alarms:
            answer = f"**TROUBLESHOOTING: {alarms[0]}**\n\n"
        else:
            answer = "**TROUBLESHOOTING:**\n\n"
        
        steps = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
        
        if alarms:
            answer += f"**Alarm Code:** {', '.join(alarms)}\n\n"
        
        if steps:
            answer += "**Steps:**\n"
            for i, step in enumerate(steps[:6], 1):
                answer += f"**{i}.** {step}\n\n"
        else:
            answer += f"{content[0][:500]}...\n\n"
        
        answer += "**General Checks:**\n"
        answer += "• Verify all connections\n"
        answer += "• Check power supply\n"
        answer += "• Review recent changes\n\n"
        
        answer += self._format_citations(pages, "troubleshooting info")
        return answer
    
    def _generate_maintenance(self, query: str, content: List[str], pages: List[int], alarms: List[str]) -> str:
        answer = "**MAINTENANCE:**\n\n"
        
        steps = []
        for text in content:
            steps.extend(extract_numbered_steps(text))
        
        if steps:
            answer += "**Tasks:**\n"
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
            answer += f"**Related Alarms:** {', '.join(alarms)}\n\n"
        
        answer += self._format_citations(pages, "additional information")
        return answer
    
    def _format_citations(self, pages: List[int], content_type: str) -> str:
        if not pages:
            return ""
        
        if len(pages) == 1:
            return f"**Reference: Page {pages[0]}** - See manual for {content_type}."
        elif len(pages) == 2:
            return f"**Reference: Pages {pages[0]}, {pages[1]}** - See manual for {content_type}."
        else:
            return f"**Reference: Pages {', '.join(map(str, pages[:-1]))}, {pages[-1]}** - See manual for {content_type}."