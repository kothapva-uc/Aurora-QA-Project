# main.py - RAG API with Hybrid Query Expansion (Final Fix)

import os
import faiss
import json
import numpy as np
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from fuzzywuzzy import fuzz 
import re 

# --- Configuration & Initialization ---
# The deployment environment (Hugging Face Spaces) will set this via Secrets
HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
if not HF_API_KEY:
    # Fail fast if the secret is not set in the environment
    print("FATAL: HUGGINGFACE_API_KEY environment variable is not set. Exiting.")
    exit(1)

# Shared configuration
INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "message_metadata.json"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
RAG_TOP_K = 5 # Number of best messages sent to LLM
RAG_TOP_K_SEARCH = 30 # Number of candidates retrieved from FAISS (higher for depth)

# --- FastAPI App Definition ---
app = FastAPI(
    title="Member Data RAG QA Service (Optimized)",
    description="A service with Metadata-Aware RAG and Hybrid Query Expansion."
)
# -----------------------------------------------------------------------------------

# Global components
INDEX: faiss.Index = None
METADATA: List[Dict[str, Any]] = None
EMBEDDING_MODEL: SentenceTransformer = None
LLM_CLIENT: InferenceClient = None

# --- Pydantic Schemas ---
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str

# --- Helper Functions ---
@app.on_event("startup")
async def startup_event():
    """Load the index, metadata, and models on application startup."""
    global INDEX, METADATA, EMBEDDING_MODEL, LLM_CLIENT
    print("Loading RAG components...")

    # Load FAISS Index
    try:
        INDEX = faiss.read_index(INDEX_FILE)
        print(f"Loaded FAISS index with {INDEX.ntotal} vectors.")
    except Exception as e:
        raise FileNotFoundError(f"FAISS index file not found: {INDEX_FILE}. Run data_handler.py first. Error: {e}")

    # Load Metadata
    try:
        with open(METADATA_FILE, 'r') as f:
            METADATA = json.load(f)
        print(f"Loaded {len(METADATA)} metadata records.")
    except Exception as e:
        raise FileNotFoundError(f"Metadata file not found: {METADATA_FILE}. Error: {e}")
    
    # Load Embedding Model
    EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    # Initialize Hugging Face Inference Client with explicit timeout
    LLM_CLIENT = InferenceClient(
        token=HF_API_KEY, 
        timeout=60.0  # Set a generous 60-second timeout for cold start
    )
    print(f"Initialized LLM client for model: {LLM_MODEL_ID} with 60s timeout.")
    print("Startup complete. RAG Service is ready.")


def extract_user_name(question: str, available_names: List[str]) -> str | None:
    """
    FIXED: Uses a robust fuzzy matching system with a lower threshold to capture 
    single names (like 'Amina') from complex full names ('Amina Van Den Berg').
    """
    question_lower = question.lower()
    
    best_match_name = None
    # CRITICAL FIX: Lowered threshold significantly to 60 for single-word name matches.
    best_score = 60 
    
    # 1. Exact Substring Match (Highest confidence, should catch "Vikram Desai" in the query)
    for name in available_names:
        if name.lower() in question_lower:
            return name
            
    # 2. Fuzzy Match Fallback (For single names like "Amira" or "Vikram")
    # Heuristic: Find the likely subject name token in the question
    question_tokens = [t for t in question_lower.split() if t not in ['how', 'many', 'does', 'is', 'a', 'the', 'what', 'are', 'i']]
    
    if not question_tokens:
        return None # No meaningful subject found
        
    subject_token = question_tokens[0] # Assume the first remaining token is the subject name
    
    # Iterate through all available names
    for full_name in available_names:
        full_name_lower = full_name.lower()
        first_name = full_name.split()[0].lower()
        
        # Use token_sort_ratio to compare the subject token (e.g., 'amina') 
        # against the first name from the data ('amina'). This should result in 100.
        score = fuzz.token_sort_ratio(subject_token, first_name)
        
        # If the score meets the high confidence threshold, it's the right person.
        if score >= best_score:
             best_score = score
             best_match_name = full_name 
             # Optimization: If we find a perfect token match, we can stop early
             if score == 100:
                return full_name

    # The highest scoring name will be returned if it meets the minimum threshold (60)
    return best_match_name


def generate_rag_prompt_messages(question: str, context_messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Generates the prompt list in the Chat Completions format (System/User roles)."""
    
    context_str = "\n".join([
        f"- {msg['user_name']} said: {msg['message']}" 
        for msg in context_messages
    ])

    system_instruction = (
        "You are a personalized assistant answering questions about member activities. "
        "Your response must be **concise, direct, and based ONLY** on the 'Relevant Messages' provided below. "
        "If the information is not present, state clearly that the requested information is unavailable."
    )

    user_prompt = (
        f"Relevant Messages:\n---\n{context_str}\n---\n"
        f"Question: \"{question}\""
    )

    # Return the message list required by the chat completion API
    return [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt}
    ]

# --- QUERY EXPANSION CORE (Replaced with Lexical) ---
def generate_expanded_queries(question: str) -> List[str]:
    """
    Uses internal lexical substitution (Synonym-Based Expansion) 
    instead of an unreliable LLM call for query generation.
    """
    
    expanded_queries = [question]
    
    # Simple Lexical Expansion (Synonyms)
    synonym_map = {
        "car": ["vehicle", "automobile", "auto", "cars", "vehicles"],
        "trip": ["travel", "journey", "vacation", "flight"],
        "restaurant": ["dining", "eatery", "cuisine", "food", "reservations"],
        "have": ["own", "possess", "bought", "purchase"],
        "how many": ["count of", "number of", "total", "quantity"]
    }
    
    question_lower = question.lower()
    tokens = question_lower.split()
    
    # Check for keywords and add expanded queries
    for key, synonyms in synonym_map.items():
        if key in question_lower:
            for synonym in synonyms:
                # Create a new query by replacing the key with the synonym
                new_query = question_lower.replace(key, synonym)
                if new_query not in expanded_queries:
                    expanded_queries.append(new_query)
    
    # Filter out redundant queries and return only unique ones
    return list(set(expanded_queries))

# --- RAG Core Logic ---
def run_rag_pipeline(question: str) -> str:
    """The main RAG function combining expansion, retrieval, and generation."""
    
    all_names = list(set([m['user_name'] for m in METADATA]))
    target_name = extract_user_name(question, all_names)
    
    if not target_name:
        # Returning a more specific error for failed name match
        return f"Unable to identify a member in the question. Please use the member's full name (e.g., 'Vikram Desai')."

    # 1. Filter Metadata: Get indices belonging only to the target user
    allowed_indices = [
        i for i, m in enumerate(METADATA) 
        if m['user_name'].lower() == target_name.lower()
    ]
    
    if not allowed_indices:
        return f"No messages indexed for member: {target_name}. Retrieval filter failed."

    # 2. Query Expansion (Now using the fast, deterministic lexical method)
    expanded_queries = generate_expanded_queries(question)
    print(f"DEBUG: Extracted Name: {target_name}. Expanded Queries: {expanded_queries}")

    # 3. Parallel Semantic Search 
    all_retrieved_indices = set()
    
    for query in expanded_queries:
        query_vector = EMBEDDING_MODEL.encode(query, convert_to_numpy=True).astype('float32').reshape(1, -1)
        
        # INCREASED DEPTH: Search 30 candidates from FAISS
        D, I = INDEX.search(query_vector, k=min(RAG_TOP_K_SEARCH, INDEX.ntotal))
        
        # Filter the search results by the allowed user indices
        for doc_id in I[0]:
            if doc_id >= 0 and doc_id in allowed_indices:
                all_retrieved_indices.add(doc_id)
                
    # 4. Consolidate and Format Retrieved Context
    retrieved_messages = []
    
    for doc_id in sorted(list(all_retrieved_indices))[:RAG_TOP_K]:
        message_data = METADATA[doc_id]
        retrieved_messages.append(message_data)
        
    if not retrieved_messages:
        return f"Found member {target_name}, but no relevant messages matched the expanded queries. Try a different phrasing."

    print(f"DEBUG: Retrieved {len(retrieved_messages)} context chunks.")
    print(f"DEBUG CONTEXT: {[m['message'] for m in retrieved_messages]}") # Print context for manual verification

    # 5. Final LLM Generation
    final_prompt_messages = generate_rag_prompt_messages(question, retrieved_messages)
    
    try:
        response = LLM_CLIENT.chat.completions.create(
            model=LLM_MODEL_ID,
            messages=final_prompt_messages,
            temperature=0.01, 
            max_tokens=256,
        )
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"LLM Error (Hugging Face): {e}")
        return "The LLM request timed out. Please try again or wait a moment for the free endpoint to become available."


# --- API Endpoint ---
@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    try:
        answer = run_rag_pipeline(request.question)
        return AnswerResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# --- Local Server Run Command ---
if __name__ == "__main__":
    import uvicorn
    # IMPORTANT: Ensure data_handler.py has run successfully to create index files!
    uvicorn.run(app, host="0.0.0.0", port=8000)