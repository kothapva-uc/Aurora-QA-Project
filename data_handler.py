# data_handler.py - Optimized for Cleaner Indexing and Context
import os
import requests
import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any
from uuid import UUID 
from dotenv import load_dotenv

load_dotenv() 

# --- CONFIGURATION ---
BASE_API_URL = "https://november7-730026606190.europe-west1.run.app/messages/"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
BATCH_SIZE = 100
INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "message_metadata.json"

# --- 1. Paginated Data Fetching ---
def fetch_all_messages(step_size: int = BATCH_SIZE) -> List[Dict[str, Any]] | None:
    """
    Fetches all messages using the non-standard pagination scheme.
    Returns None if any fetch fails, ensuring either a full dataset or no dataset is indexed.
    """
    print("--- Starting Data Fetch ---")
    all_messages = []
    current_skip = 0
    total_expected = 0 

    # 1a. Get the total count and first page
    try:
        api_limit = current_skip + step_size
        params = {'skip': current_skip, 'limit': api_limit}
        
        response = requests.get(BASE_API_URL, params=params)
        response.raise_for_status() 
        data = response.json()
        
        total_expected = data.get('total', 0)
        items = data.get('items', [])
        
        if not items and total_expected > 0:
             print("CRITICAL: Total messages is non-zero, but first page fetch returned zero items.")
             return None 

        all_messages.extend(items)
        print(f"Total messages expected (API reported): {total_expected}")
        print(f"Fetched {len(all_messages)} total messages. (Received this batch: {len(items)}, Skip: 0, Limit: {api_limit})")
        
        current_skip += step_size
        
    except requests.exceptions.RequestException as e:
        print(f"CRITICAL FETCH ERROR (Page 1): {e}")
        return None 

    # 1b. Loop through remaining pages
    while len(all_messages) < total_expected:
        try:
            api_limit = current_skip + step_size
            params = {'skip': current_skip, 'limit': api_limit}
            
            response = requests.get(BASE_API_URL, params=params)
            response.raise_for_status() 

            data = response.json()
            items = data.get('items', [])
            
            if not items:
                 print(f"Reached end of data prematurely at skip {current_skip}. Breaking loop.")
                 break 

            all_messages.extend(items)
            
            print(f"Fetched {len(all_messages)} total messages. (Received this batch: {len(items)}, Skip: {current_skip}, Limit: {api_limit})")
            
            current_skip += step_size
            
        except requests.exceptions.RequestException as e:
            print(f"CRITICAL FETCH ERROR at skip {current_skip}: {e}. Stopping data fetch.")
            return None 

    if len(all_messages) < total_expected:
         print(f"WARNING: Fetched {len(all_messages)} but expected {total_expected}. Indexing aborted for safety.")
         return None
         
    return all_messages

# --- 2. Build and Save FAISS Index ---
def build_and_save_index(messages: List[Dict[str, Any]] | None):
    """
    Groups messages by user, creates contextual text, and indexes the entire corpus.
    """
    if not messages:
        print("Indexing aborted: No messages available due to fetch error.")
        if os.path.exists(INDEX_FILE): os.remove(INDEX_FILE)
        if os.path.exists(METADATA_FILE): os.remove(METADATA_FILE)
        return

    print("--- Loading Embedding Model ---")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    # Prepare final indexed documents (one per user message, with user context)
    indexed_documents = []
    
    for i, msg in enumerate(messages):
        # 1. Strip unnecessary fields before saving to metadata (as requested)
        metadata = {
            "user_name": msg['user_name'],
            "original_id": i, 
            # Note: 'id', 'user_id', 'timestamp' are deliberately excluded here.
        }
        
        # 2. Contextualize the text for embedding model (Crucial for RAG)
        contextual_text = f"{msg['user_name']} said: {msg['message']}"
        
        # 3. Store the contextual text AND metadata for later retrieval
        indexed_documents.append({
            'text': contextual_text,
            'metadata': metadata,
            'original_message': msg['message'] 
        })

    # Prepare lists for embedding and metadata saving
    message_texts = [doc['text'] for doc in indexed_documents]
    metadata_list = [
        {
            'user_name': doc['metadata']['user_name'],
            'message': doc['original_message'],
            'id': i # The sequential index used for FAISS mapping
        } for i, doc in enumerate(indexed_documents)
    ]
    
    print(f"--- Generating Embeddings for {len(message_texts)} documents ---")
    try:
        device = 'cuda' if faiss.get_num_gpus() > 0 else 'cpu'
        embeddings = model.encode(message_texts, convert_to_numpy=True, device=device)
    except Exception as e:
        print(f"CRITICAL ERROR during embedding: {e}. Indexing aborted.")
        return

    d = embeddings.shape[1]
    print(f"Embedding dimension (d): {d}")

    # Build the FAISS Index
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    # Save the index and metadata
    faiss.write_index(index, INDEX_FILE)
    
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata_list, f, indent=4, default=lambda x: str(x) if isinstance(x, (UUID)) else x)

    print(f"--- Index and Metadata Saved: {INDEX_FILE} & {METADATA_FILE} ---")
    
# --- Main execution block ---
if __name__ == "__main__":
    messages = fetch_all_messages()
    build_and_save_index(messages)