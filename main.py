# main.py
from config import Config
from rag_system import FanucRAGSystem

def main():
    config = Config.from_env()
    
    if not config.gemini_api_key:
        print("Warning: GEMINI_API_KEY not set. Using template-based generation only.")
    else:
        print(f"Using Gemini model: {config.gemini_model}")
    
    rag_system = FanucRAGSystem(config)
    
    pdf_path = "/home/swapnil/Downloads/fanuc-crx-educational-cell-manual.pdf"
    rag_system.process_manual(pdf_path)
    
    test_queries = [
        "SRVO-062 alarm troubleshooting",
        "How to perform emergency stop procedure",
        "Weekly maintenance checklist",
        "What should I do if contact stop function is not working",
        "Robot calibration procedure after motor replacement"
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        
        result = rag_system.query(query, top_k=3)
        
        print(f"\n{result['answer']}")
        
        print("\n\nDetailed Sources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"\n{i}. [{source['type']}] {source['section']}")
            print(f"   Page: {source['page']} | Score: {source['score']:.3f}")
            if source['alarm_code']:
                print(f"   Alarm: {source['alarm_code']}")

if __name__ == "__main__":
    main()