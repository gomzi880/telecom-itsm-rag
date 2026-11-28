import sys
import os

# Add local directory to python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.telecom_itsm_kb import PAGE_SPLITS, TELECOM_ITSM_DOCUMENT, SAMPLE_QUESTIONS
from rag_engine import TelecomITSMKnowledgeBase, TelecomRAGEngine

def test_rag_pipeline():
    print("=== Testing Telecom ITSM Knowledge Base ===")
    assert len(PAGE_SPLITS) == 3, f"Expected 3 pages, found {len(PAGE_SPLITS)}"
    print(f"[PASS] 3 Pages configured successfully.")
    
    chunks = TelecomITSMKnowledgeBase.get_chunks()
    assert len(chunks) >= 6, f"Expected at least 6 chunks, found {len(chunks)}"
    print(f"[PASS] Generated {len(chunks)} semantic chunks with metadata.")
    for c in chunks[:3]:
        print(f"  - {c['chunk_id']}: Page {c['page_number']} | {c['section']} ({len(c['text'])} chars)")
        
    print("\n=== Testing RAG Engine Initialization ===")
    engine = TelecomRAGEngine()
    configured, msg = engine.is_configured()
    print(f"Configuration Status (without keys): {configured} ({msg})")
    
    print("\n=== Testing Keyword / Fallback Retrieval ===")
    test_queries = [
        "What is the target MTTR for P1 Critical Outage?",
        "What command scales UPF worker pods?",
        "What are the rollback conditions for maintenance window?"
    ]
    for q in test_queries:
        retrieved = engine.retrieve(q, top_k=2)
        assert len(retrieved) > 0, f"Retrieval failed for query: {q}"
        top = retrieved[0]
        print(f"Query: '{q}'")
        print(f"  -> Top Result: {top['title']} | Score: {top.get('similarity_score')}")
        
    print("\n=== Testing Grounded Prompting Format ===")
    sample_retrieved = engine.retrieve(SAMPLE_QUESTIONS[0], top_k=2)
    response = engine.generate_grounded_answer(SAMPLE_QUESTIONS[0], sample_retrieved)
    assert "answer" in response
    print(f"[PASS] Answer generation returned expected structure.")
    print("All initial tests passed!")

if __name__ == "__main__":
    test_rag_pipeline()
