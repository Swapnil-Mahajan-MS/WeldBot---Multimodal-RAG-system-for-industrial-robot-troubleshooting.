# app.py - Flask REST API for Fanuc RAG
from flask import Flask, request, jsonify
from flask_cors import CORS
from config import Config
from rag_system import FanucRAGSystem
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for web access

# Initialize RAG system once at startup
config = Config.from_env()
rag_system = FanucRAGSystem(config)

# Process manual at startup
PDF_PATH = os.getenv("MANUAL_PATH", "/home/swapnil/Downloads/fanuc-crx-educational-cell-manual.pdf")
print(f"Loading manual from: {PDF_PATH}")
rag_system.process_manual(PDF_PATH)
print("RAG system ready for queries")

@app.route('/', methods=['GET'])
def home():
    """Root endpoint with API info"""
    return jsonify({
        "service": "Fanuc RAG API",
        "version": "1.0.0",
        "status": "running",
        "model": "mistral-7b (ollama)",
        "endpoints": {
            "health": "/health",
            "query": "POST /query",
            "search": "POST /search"
        },
        "example_request": {
            "url": "/query",
            "method": "POST",
            "body": {
                "question": "SRVO-062 alarm troubleshooting",
                "top_k": 5
            }
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model": "mistral-7b",
        "total_chunks": len(rag_system.chunks)
    })

@app.route('/query', methods=['POST'])
def query():
    """Main query endpoint"""
    try:
        data = request.json
        question = data.get('question', '')
        top_k = data.get('top_k', 5)
        
        if not question:
            return jsonify({"error": "No question provided"}), 400
        
        result = rag_system.query(question, top_k=top_k)
        
        return jsonify({
            "success": True,
            "question": question,
            "answer": result['answer'],
            "sources": result['sources']
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/search', methods=['POST'])
def search():
    """Search for relevant chunks without generating answer"""
    try:
        data = request.json
        query_text = data.get('query', '')
        top_k = data.get('top_k', 10)
        
        if not query_text:
            return jsonify({"error": "No query provided"}), 400
        
        results = rag_system.retriever.search(query_text, None, top_k)
        
        return jsonify({
            "success": True,
            "results": [
                {
                    "text": r.chunk.text,
                    "page": r.chunk.page_num,
                    "section": r.chunk.section,
                    "type": r.chunk.chunk_type,
                    "score": r.final_score
                }
                for r in results
            ]
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

if __name__ == '__main__':
    # Run on all interfaces, port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)