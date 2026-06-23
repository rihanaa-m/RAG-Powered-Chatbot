"""
Task 3: RAG Pipeline Implementation
This script implements the retrieval and generation pipeline using the vector store.
"""

import pickle
import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TASK 3: RAG PIPELINE IMPLEMENTATION")
print("="*60)

# ============================================================================
# 1. Load Vector Store and Components
# ============================================================================
print("\n[1/4] Loading vector store components...")

# Load FAISS index
index = faiss.read_index('vector_store/faiss_index.bin')
print(f"FAISS index loaded with {index.ntotal} vectors")

# Load chunks and metadata
with open('vector_store/chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)

with open('vector_store/chunk_metadata.pkl', 'rb') as f:
    chunk_metadata = pickle.load(f)

with open('vector_store/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('vector_store/config.pkl', 'rb') as f:
    config = pickle.load(f)

print(f"Loaded {len(chunks)} chunks")
print(f"Loaded {len(chunk_metadata)} metadata entries")

# ============================================================================
# 2. Retriever Implementation
# ============================================================================
print("\n[2/4] Implementing retriever...")

def retrieve_relevant_chunks(query, top_k=5):
    """
    Retrieve the top-k most relevant chunks for a given query.
    
    Args:
        query (str): User's question
        top_k (int): Number of chunks to retrieve
    
    Returns:
        list: List of tuples (chunk_text, metadata, score)
    """
    # Transform query using the same TF-IDF vectorizer
    query_embedding = vectorizer.transform([query]).toarray()
    
    # Search in FAISS index
    distances, indices = index.search(query_embedding.astype('float32'), top_k)
    
    # Retrieve chunks and metadata
    results = []
    for i in range(len(indices[0])):
        idx = indices[0][i]
        distance = distances[0][i]
        chunk_text = chunks[idx]
        metadata = chunk_metadata[idx]
        results.append({
            'chunk': chunk_text,
            'metadata': metadata,
            'score': float(distance)
        })
    
    return results

# Test the retriever
test_query = "What are common complaints about credit cards?"
print(f"\nTest query: {test_query}")
results = retrieve_relevant_chunks(test_query, top_k=3)
print(f"Retrieved {len(results)} chunks")
for i, result in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(f"Score: {result['score']:.4f}")
    print(f"Product: {result['metadata']['product']}")
    print(f"Chunk preview: {result['chunk'][:200]}...")

# ============================================================================
# 3. Prompt Engineering
# ============================================================================
print("\n[3/4] Designing prompt template...")

PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. Use the following retrieved complaint excerpts to formulate your answer. If the context doesn't contain the answer, state that you don't have enough information.

Context:
{context}

Question: {question}

Answer:"""

def format_context(results):
    """Format retrieved chunks into context string."""
    context_parts = []
    for i, result in enumerate(results, 1):
        context_parts.append(f"Excerpt {i} (Product: {result['metadata']['product']}):")
        context_parts.append(result['chunk'])
    return "\n\n".join(context_parts)

def generate_prompt(query, retrieved_chunks):
    """Generate the full prompt for the LLM."""
    context = format_context(retrieved_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=query)
    return prompt

# Test prompt generation
print("\nTest prompt generation:")
test_prompt = generate_prompt(test_query, results)
print(test_prompt[:500] + "...")

# ============================================================================
# 4. Simple Generator (Mock Implementation)
# ============================================================================
print("\n[4/4] Implementing generator...")

def generate_answer(query, retrieved_chunks):
    """
    Generate an answer based on retrieved chunks.
    This is a simple rule-based implementation for demonstration.
    In a production system, this would use an LLM API.
    """
    context = format_context(retrieved_chunks)
    
    # Simple rule-based answer generation
    answer_parts = []
    answer_parts.append(f"Based on the retrieved complaint excerpts, here's what I found about '{query}':\n")
    
    # Count mentions by product
    product_counts = {}
    for result in retrieved_chunks:
        product = result['metadata']['product']
        product_counts[product] = product_counts.get(product, 0) + 1
    
    if product_counts:
        answer_parts.append("\nComplaints by product category:")
        for product, count in product_counts.items():
            answer_parts.append(f"- {product}: {count} relevant excerpts")
    
    # Add sample excerpts
    answer_parts.append("\n\nSample complaint excerpts:")
    for i, result in enumerate(retrieved_chunks[:2], 1):
        answer_parts.append(f"\n{i}. {result['chunk'][:300]}...")
    
    answer_parts.append("\n\nNote: This is a rule-based demonstration. For production use, integrate with an LLM API (e.g., OpenAI, Hugging Face, or local models).")
    
    return "\n".join(answer_parts)

# Test the generator
print("\nTest answer generation:")
test_answer = generate_answer(test_query, results)
print(test_answer)

# ============================================================================
# 5. Save RAG Pipeline Components
# ============================================================================
print("\nSaving RAG pipeline components...")

# Save the RAG functions as a module
rag_functions = {
    'retrieve_relevant_chunks': retrieve_relevant_chunks,
    'format_context': format_context,
    'generate_prompt': generate_prompt,
    'generate_answer': generate_answer,
    'PROMPT_TEMPLATE': PROMPT_TEMPLATE
}

# Save configuration
rag_config = {
    'top_k': 5,
    'prompt_template': PROMPT_TEMPLATE,
    'vector_store_config': config
}

with open('vector_store/rag_config.pkl', 'wb') as f:
    pickle.dump(rag_config, f)

print("RAG pipeline components saved")

print("\n" + "="*60)
print("TASK 3 SUMMARY")
print("="*60)
print("✓ Vector store loaded successfully")
print("✓ Retriever implemented with TF-IDF + FAISS")
print("✓ Prompt template designed")
print("✓ Generator implemented (rule-based demo)")
print("✓ RAG pipeline components saved")
print("\nNote: For production use, replace the rule-based generator with an LLM API.")
print("="*60)
