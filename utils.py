# utils.py
import re
import hashlib
from typing import List, Dict

def extract_alarm_codes(text: str) -> List[str]:
    pattern = r'((?:SRVO|MOTN|SYS|PRIO|SVGN|SRDY|SYST)-\d{3}|BZAL|BLAL|CKAL|RCAL)'
    return [m.group(1) for m in re.finditer(pattern, text)]

def generate_chunk_id(text: str, page_num: int, section: str) -> str:
    content_hash = hashlib.sha256(text.encode()).hexdigest()[:12]
    return f"p{page_num}_s{hash(section) % 10000}_{content_hash}"

def normalize_query(query: str) -> str:
    expansions = {
        'e-stop': 'emergency stop',
        'estop': 'emergency stop',
        'cal': 'calibration',
        'maint': 'maintenance',
        'proc': 'procedure',
        'tbl': 'troubleshooting'
    }
    query_lower = query.lower()
    for abbrev, full in expansions.items():
        query_lower = query_lower.replace(abbrev, full)
    return query_lower

def extract_numbered_steps(text: str, max_steps: int = 10) -> List[str]:
    patterns = [
        r'(\d+\.\s+[^\n]{15,})',
        r'(\d+\)\s+[^\n]{15,})',
        r'(Step\s+\d+[:\s]+[^\n]{15,})'
    ]
    steps = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            clean = re.sub(r'^\d+[.\)]\s*|^Step\s+\d+[:\s]*', '', match, flags=re.IGNORECASE).strip()
            if len(clean) > 15 and clean not in steps:
                steps.append(clean)
    return steps[:max_steps]

def extract_safety_warnings(text: str, max_warnings: int = 5) -> List[str]:
    patterns = [
        r'WARNING[:\s]+([^\n]{15,})',
        r'CAUTION[:\s]+([^\n]{15,})',
        r'DANGER[:\s]+([^\n]{15,})'
    ]
    warnings = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        warnings.extend([m.strip() for m in matches if len(m.strip()) > 15])
    return list(dict.fromkeys(warnings))[:max_warnings]