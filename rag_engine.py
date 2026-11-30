import os
import json
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple, Optional
from openai import OpenAI
from data.telecom_itsm_kb import PAGE_SPLITS, TELECOM_ITSM_DOCUMENT

class TelecomITSMKnowledgeBase:
    """Handles semantic chunking and metadata attribution for the 3-page ITSM document."""
    
    @staticmethod
    def get_chunks() -> List[Dict[str, Any]]:
        chunks = []
        chunk_idx = 1
        
        # Explicit granular chunks matching document sections for high-precision retrieval
        for page in PAGE_SPLITS:
            page_num = page["page_number"]
            page_title = page["title"]
            raw_content = page["content"]
            
            # Split by section headers e.g. "1.1 ", "1.2 ", etc.
            lines = raw_content.split("\n")
            current_section = "Overview"
            current_lines = []
            
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("==="):
                    continue
                # Check for section header like 1.1, 2.1, 3.1
                if any(stripped.startswith(f"{page_num}.{i}") for i in range(1, 10)):
                    if current_lines:
                        chunk_text = "\n".join(current_lines).strip()
                        if chunk_text:
                            chunks.append({
                                "chunk_id": f"CHUNK-P{page_num}-{chunk_idx}",
                                "page_number": page_num,
                                "section": current_section,
                                "title": f"Page {page_num}: {current_section}",
                                "text": chunk_text
                            })
                            chunk_idx += 1
                        current_lines = []
                    current_section = stripped.split(":", 1)[0] if ":" in stripped else stripped
                current_lines.append(line)
                
            if current_lines:
                chunk_text = "\n".join(current_lines).strip()
                if chunk_text:
                    chunks.append({
                        "chunk_id": f"CHUNK-P{page_num}-{chunk_idx}",
                        "page_number": page_num,
                        "section": current_section,
                        "title": f"Page {page_num}: {current_section}",
                        "text": chunk_text
                    })
                    chunk_idx += 1
                    
        return chunks


class TelecomRAGEngine:
    """FAISS-based vector indexer with text-embedding-3-small and deepseek-chat grounding."""
    
    def __init__(self, openai_api_key: Optional[str] = None, deepseek_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.deepseek_api_key = deepseek_api_key or os.getenv("DEEPSEEK_API_KEY")
        
        self.embedding_model = "text-embedding-3-small"
        self.embedding_dimension = 1536
        self.llm_model = "deepseek-chat"
        self.deepseek_base_url = "https://api.deepseek.com"
        
        self.chunks: List[Dict[str, Any]] = TelecomITSMKnowledgeBase.get_chunks()
        self.index: Optional[faiss.IndexFlatIP] = None
        self.cached_embeddings: Optional[np.ndarray] = None
        self.embedding_error: Optional[str] = None
        
        # Initialize OpenAI Client for Embeddings
        self.openai_client = None
        if self.openai_api_key:
            self.openai_client = OpenAI(api_key=self.openai_api_key)
            
        # Initialize DeepSeek Client (OpenAI-compatible)
        self.deepseek_client = None
        if self.deepseek_api_key:
            self.deepseek_client = OpenAI(
                api_key=self.deepseek_api_key,
                base_url=self.deepseek_base_url
            )

    def is_configured(self) -> Tuple[bool, str]:
        """Check if both OpenAI and DeepSeek keys are set."""
        if not self.openai_api_key and not self.deepseek_api_key:
            return False, "Missing both OpenAI and DeepSeek API keys."
        if not self.openai_api_key:
            return False, "Missing OpenAI API key (required for text-embedding-3-small)."
        if not self.deepseek_api_key:
            return False, "Missing DeepSeek API key (required for deepseek-chat)."
        return True, "Configured and ready."

    def build_or_load_index(self) -> bool:
        """Create FAISS Index using OpenAI text-embedding-3-small with fallback handling."""
        if not self.openai_client:
            return False
            
        texts = [f"Title: {c['title']}\nSection: {c['section']}\n\n{c['text']}" for c in self.chunks]
        
        try:
            # Call OpenAI embedding endpoint
            response = self.openai_client.embeddings.create(
                input=texts,
                model=self.embedding_model
            )
            
            raw_embeddings = [record.embedding for record in response.data]
            embeddings = np.array(raw_embeddings, dtype=np.float32)
            
            # Normalize for Cosine Similarity using Inner Product (IndexFlatIP)
            faiss.normalize_L2(embeddings)
            self.index = faiss.IndexFlatIP(self.embedding_dimension)
            self.index.add(embeddings)
            self.cached_embeddings = embeddings
            self.embedding_error = None
            return True
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "credits" in err_msg.lower():
                self.embedding_error = "OpenAI Quota Exceeded (429 - No credits remaining). Fallback retriever active."
            else:
                self.embedding_error = f"Embedding error: {err_msg}"
            return False

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant document chunks with cosine similarity scores."""
        if not self.index or not self.openai_client:
            # Fallback keyword-based matching for preview / demo when keys not yet provided
            results = []
            q_lower = query.lower()
            for chunk in self.chunks:
                score = 0.0
                words = [w for w in q_lower.split() if len(w) > 3]
                if words:
                    matches = sum(1 for w in words if w in chunk["text"].lower() or w in chunk["section"].lower())
                    score = min(0.99, matches / len(words))
                if score > 0.1:
                    results.append({
                        **chunk,
                        "similarity_score": round(float(score), 4)
                    })
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            return results[:top_k] if results else [dict(self.chunks[0], similarity_score=0.5)]

        # Get query embedding
        query_response = self.openai_client.embeddings.create(
            input=[query],
            model=self.embedding_model
        )
        q_emb = np.array([query_response.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(q_emb)
        
        scores, indices = self.index.search(q_emb, top_k)
        retrieved = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.chunks):
                item = dict(self.chunks[idx])
                item["similarity_score"] = round(float(score), 4)
                retrieved.append(item)
                
        return retrieved

    def generate_grounded_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate answer using deepseek-chat strictly grounded in retrieved chunks."""
        if not self.deepseek_client:
            # Informative demo message when keys are absent
            context_summary = "\n".join([f"- [{c['title']}]: {c['text'][:120]}..." for c in retrieved_chunks])
            return {
                "answer": (
                    "⚠️ **DeepSeek API Key is not configured yet.**\n\n"
                    "However, the vector retrieval pipeline identified the following relevant chunks from the Telecom ITSM document:\n\n"
                    f"{context_summary}\n\n"
                    "Please provide your `DEEPSEEK_API_KEY` (and `OPENAI_API_KEY`) in the sidebar or via Streamlit Cloud Secrets to generate live grounded answers."
                ),
                "model": "deepseek-chat (offline preview)",
                "grounded": True,
                "sources": retrieved_chunks
            }

        # Build grounded context
        context_blocks = []
        for i, c in enumerate(retrieved_chunks, 1):
            context_blocks.append(
                f"--- CONTEXT BLOCK {i} ---\n"
                f"Page: {c['page_number']}\n"
                f"Section: {c['section']}\n"
                f"Title: {c['title']}\n"
                f"Text:\n{c['text']}\n"
            )
        context_str = "\n".join(context_blocks)

        system_prompt = (
            "You are a carrier-grade Telecom IT Service Management (ITSM) Operations AI Specialist. "
            "Your task is to answer user inquiries regarding Telecom incident severity, SLAs, Standard Operating Procedures (SOPs), "
            "escalations, Change Advisory Board (CAB) rules, and post-mortems.\n\n"
            "CRITICAL GROUNDING RULES:\n"
            "1. Answer ONLY and EXCLUSIVELY using facts explicitly stated in the provided CONTEXT below.\n"
            "2. DO NOT make assumptions, extrapolate, or use general telecom knowledge outside the context.\n"
            "3. If the provided context does NOT contain enough information to answer the question, you MUST explicitly state:\n"
            "   'Based on the provided Telecom ITSM documentation, this information is not available.'\n"
            "4. Always cite the exact Page Number and Section (e.g., [Page 1, Section 1.2]) when stating metrics, SOP steps, or policies.\n"
            "5. Keep responses concise, clear, and structured for Network Operations Center (NOC) engineers."
        )

        user_prompt = (
            f"TELECOM ITSM CONTEXT:\n{context_str}\n\n"
            f"USER QUESTION: {query}\n\n"
            f"Provide a strictly grounded answer based only on the context above:"
        )

        try:
            response = self.deepseek_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,  # Zero temperature for maximum deterministic grounding
                max_tokens=800
            )
            answer_text = response.choices[0].message.content
            return {
                "answer": answer_text,
                "model": self.llm_model,
                "grounded": True,
                "sources": retrieved_chunks
            }
        except Exception as e:
            return {
                "answer": f"❌ Error communicating with DeepSeek API ({self.llm_model}): {str(e)}",
                "model": self.llm_model,
                "grounded": False,
                "sources": retrieved_chunks
            }
