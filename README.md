# Fanuc RAG System - Intelligent Manual Assistant

A Retrieval-Augmented Generation (RAG) system for querying Fanuc CRX Educational Cell manuals using local LLMs and hybrid search.

## Features

- **Local LLM**: Uses Ollama (Mistral-7B) for free, local answer generation
- **Hybrid Search**: Combines dense embeddings (FAISS), BM25, and alarm code matching
- **Multi-modal**: Supports text and image retrieval using CLIP
- **Smart Chunking**: Semantic chunking with content classification (alarms, safety, procedures, etc.)
- **Reranking**: Cross-encoder reranking for improved relevance
- **REST API**: Flask-based API for easy integration
- **Web UI**: Clean, modern chat interface for end users

## Architecture

```
┌─────────────┐
│   PDF       │
│   Manual    │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  Manual Processor   │
│  - OCR (Tesseract)  │
│  - Image Extraction │
│  - Semantic Chunking│
└──────┬──────────────┘
       │
       ▼
┌─────────────────────────────────┐
│      Embedding & Indexing       │
│  - Text: all-mpnet-base-v2      │
│  - Images: CLIP ViT-B/32        │
│  - FAISS: Vector search         │
│  - BM25: Keyword search         │
│  - Alarm Index: Exact match     │
└──────┬──────────────────────────┘
       │
       ▼
┌─────────────────────┐
│  Hybrid Retriever   │
│  - Dense similarity │
│  - Sparse matching  │
│  - Priority boosting│
│  - Reranking        │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Answer Generator   │
│  - Ollama (Mistral) │
│  - Template fallback│
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│   Flask REST API    │
│   + Web UI          │
└─────────────────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- Ollama (for local LLM)
- Tesseract OCR (optional, for scanned PDFs)

### 1. Install Ollama

```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve

# Pull Mistral model (in another terminal)
ollama pull mistral
```

### 2. Install Python Dependencies

```bash
# Create virtual environment
python3 -m venv fanuc_rag
source fanuc_rag/bin/activate  # On Windows: fanuc_rag\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 3. Install Tesseract (Optional)

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
```

## Project Structure

```
Fanuc_Rag/
├── app.py                      # Flask REST API
├── rag_system.py              # Main RAG orchestrator
├── config.py                  # Configuration management
├── processor.py               # PDF processing & chunking
├── chunker.py                 # Semantic chunking logic
├── embedder.py                # Text/image embeddings
├── indexer.py                 # FAISS index building
├── retriever.py               # Hybrid retrieval logic
├── bm25_retriever.py          # BM25 keyword search
├── answer_generator_ollama.py # Ollama answer generation
├── answer_generator.py        # Gemini fallback (optional)
├── ocr_handler.py             # OCR processing
├── image_extractor.py         # Image extraction from PDFs
├── models.py                  # Data models
├── utils.py                   # Utility functions
├── main.py                    # CLI testing interface
├── fanuc_ui.html              # Web UI
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Configuration

### Environment Variables

Create a `.env` file or export variables:

```bash
# Ollama settings (default)
export USE_OLLAMA=true
export OLLAMA_MODEL=mistral

# Gemini API (optional fallback)
export GEMINI_API_KEY=your_api_key_here
export GEMINI_MODEL=models/gemini-1.5-flash

# Manual path
export MANUAL_PATH=/path/to/fanuc-manual.pdf
```

### Configuration Options

Edit `config.py` to customize:

```python
chunk_size: int = 512           # Text chunk size
chunk_overlap: int = 100        # Overlap between chunks
top_k: int = 5                  # Number of results to retrieve
rerank_top_k: int = 15          # Results before reranking
use_hybrid_search: bool = True  # Enable BM25 + dense
use_reranker: bool = True       # Enable cross-encoder reranking
```

## Usage

### 1. Start the Flask API

```bash
python app.py
```

The API will:
- Load and process the manual (first run takes ~2-3 minutes)
- Build search indices
- Start on `http://0.0.0.0:5000`

### 2. Open the Web UI

```bash
# Option 1: Direct file open
google-chrome fanuc_ui.html

# Option 2: Serve with Python
python3 -m http.server 8080
# Then open: http://localhost:8080/fanuc_ui.html
```

### 3. Use the API Directly

**Health Check:**
```bash
curl http://localhost:5000/health
```

**Query:**
```bash
curl -X POST http://localhost:5000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How to perform emergency stop?",
    "top_k": 5
  }'
```

**Search (no answer generation):**
```bash
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "SRVO-062 alarm",
    "top_k": 10
  }'
```

### 4. CLI Testing

```bash
python main.py
```

## API Endpoints

### `GET /`
Returns API information and status

**Response:**
```json
{
  "service": "Fanuc RAG API",
  "version": "1.0.0",
  "status": "running",
  "model": "mistral-7b (ollama)",
  "endpoints": {...}
}
```

### `GET /health`
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "model": "mistral-7b",
  "total_chunks": 370
}
```

### `POST /query`
Main query endpoint with answer generation

**Request:**
```json
{
  "question": "How to troubleshoot SRVO-062 alarm?",
  "top_k": 5
}
```

**Response:**
```json
{
  "success": true,
  "question": "How to troubleshoot SRVO-062 alarm?",
  "answer": "TROUBLESHOOTING ALARM SRVO-062:\n\n**Alarm Code:** SRVO-062\n\n**Steps:**...",
  "sources": [
    {
      "chunk_id": "p27_s957_100ad372b655",
      "text": "Emergency stop procedure...",
      "page": 27,
      "section": "4.2 EMERGENCY STOP",
      "type": "reference",
      "alarm_code": null,
      "score": 4.75
    }
  ]
}
```

### `POST /search`
Search endpoint without answer generation

**Request:**
```json
{
  "query": "emergency stop",
  "top_k": 10
}
```

**Response:**
```json
{
  "success": true,
  "results": [
    {
      "text": "4.2 EMERGENCY STOP...",
      "page": 27,
      "section": "4.2 EMERGENCY STOP",
      "type": "reference",
      "score": 4.75
    }
  ]
}
```

## How It Works

### 1. Document Processing

The system extracts content from PDFs using:
- **PyMuPDF**: Native text extraction
- **Tesseract OCR**: For scanned pages
- **Image extraction**: Embedded images + full-page renders

### 2. Semantic Chunking

Text is split intelligently by:
- Section headers (e.g., "2.4.4 Safety of Operator")
- Procedures and steps
- Tables and figures
- Alarm codes (SRVO-XXX, MOTN-XXX)
- Safety warnings (WARNING, CAUTION, DANGER)

### 3. Content Classification

Each chunk is classified as:
- **Alarm**: Contains alarm codes
- **Safety**: Contains warnings/cautions
- **Troubleshooting**: Symptom-cause-remedy
- **Maintenance**: Check/replace/inspect
- **Procedure**: Step-by-step instructions
- **Reference**: General information

### 4. Multi-Index Retrieval

Three retrieval methods run in parallel:

**Dense Search (FAISS):**
- Semantic similarity using sentence embeddings
- Good for conceptual queries

**Sparse Search (BM25):**
- Keyword matching
- Good for specific terms

**Alarm Index:**
- Exact alarm code matching
- Highest priority for alarm queries

### 5. Reranking

Cross-encoder reranking improves relevance:
- Scores query-document pairs
- Reorders results by semantic relevance
- Boosts safety content to top when relevant

### 6. Answer Generation

**Ollama (Primary):**
- Local Mistral-7B model
- Template-based fallback if model fails
- No API costs, fully offline

**Gemini (Optional):**
- Cloud-based fallback
- Requires API key
- Better for complex queries

## Example Queries

- "How to perform emergency stop procedure?"
- "SRVO-062 alarm troubleshooting"
- "Weekly maintenance checklist"
- "What should I do if contact stop function is not working?"
- "Robot calibration procedure after motor replacement"
- "Safety precautions for teach mode"
- "How to replace battery?"

## Performance

- **Manual Processing**: ~2-3 minutes (one-time)
- **Query Latency**: 2-5 seconds
  - Retrieval: ~200ms
  - Answer generation: 2-4s (Ollama)
- **Memory Usage**: ~4GB RAM
- **Chunks Extracted**: ~370 from 100-page manual

## Troubleshooting

### "Ollama not connected"
```bash
# Start Ollama service
ollama serve

# Pull model if not installed
ollama pull mistral
```

### "FAISS index error"
```bash
# Reinstall FAISS
pip uninstall faiss-cpu
pip install faiss-cpu
```

### "OCR not working"
```bash
# Install Tesseract
sudo apt-get install tesseract-ocr

# Test installation
tesseract --version
```

### "Port 5000 already in use"
```bash
# Find process using port 5000
lsof -i :5000

# Kill the process
kill -9 <PID>

# Or use a different port in app.py
app.run(host='0.0.0.0', port=5001)
```

### "CORS errors in browser"
Make sure Flask-CORS is installed:
```bash
pip install flask-cors
```

## Dependencies

```
transformers>=4.30.0          # HuggingFace models
sentence-transformers>=2.2.0  # Text embeddings
torch>=2.0.0                  # Deep learning
faiss-cpu>=1.7.4              # Vector search
PyMuPDF>=1.22.0               # PDF processing
Pillow>=9.5.0                 # Image handling
numpy>=1.24.0                 # Numerical operations
rank-bm25>=0.2.2              # BM25 algorithm
flask>=2.3.0                  # Web framework
flask-cors>=4.0.0             # CORS support
pytesseract>=0.3.10           # OCR (optional)
google-generativeai>=0.3.0    # Gemini API (optional)
```

## Future Improvements

- [ ] Add support for multiple manuals
- [ ] Implement conversation history
- [ ] Add user feedback mechanism
- [ ] Support for diagram analysis
- [ ] Multi-language support
- [ ] Fine-tune embeddings on robotics terminology
- [ ] Add caching for faster responses
- [ ] Implement streaming responses
- [ ] Add authentication for production use

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## Support

For issues or questions:
- Create an issue on GitHub
- Check existing documentation
- Review the code comments

## Acknowledgments

- **Ollama**: Local LLM inference
- **HuggingFace**: Transformer models
- **FAISS**: Efficient similarity search
- **Fanuc**: Educational cell manual

---

**Built with ❤️ for robotics engineers**
