"""
Task 2: Text Chunking, Embedding, and Vector Store Indexing
This script performs text chunking, generates embeddings, and creates a vector store.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import faiss
import pickle
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TASK 2: TEXT CHUNKING, EMBEDDING, AND VECTOR STORE")
print("="*60)

# ============================================================================
# Configuration
# ============================================================================
SAMPLE_SIZE = 10000  # Target sample size (10,000-15,000 as per requirements)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = 'TF-IDF (scikit-learn)'  # Using TF-IDF due to system constraints

# Create directories
os.makedirs('vector_store', exist_ok=True)

# ============================================================================
# 1. Load Cleaned Dataset
# ============================================================================
print("\n[1/5] Loading cleaned dataset...")
df = pd.read_csv('data/filtered_complaints.csv')
print(f"Loaded {len(df)} complaints")

# ============================================================================
# 2. Create Stratified Sample
# ============================================================================
print("\n[2/5] Creating stratified sample...")

# Get distribution of standardized products
product_distribution = df['standardized_product'].value_counts()
print(f"\nOriginal distribution:")
for product, count in product_distribution.items():
    print(f"  {product}: {count:,} ({count/len(df)*100:.1f}%)")

# Calculate sample size per product (stratified sampling)
sample_per_product = {}
for product in product_distribution.index:
    sample_per_product[product] = int(SAMPLE_SIZE * (product_distribution[product] / len(df)))

print(f"\nTarget sample per product:")
total_sample = 0
for product, count in sample_per_product.items():
    print(f"  {product}: {count:,}")
    total_sample += count
print(f"\nTotal target sample: {total_sample:,}")

# Perform stratified sampling
df_sampled = pd.DataFrame()
for product in product_distribution.index:
    product_df = df[df['standardized_product'] == product]
    n_samples = sample_per_product[product]
    if len(product_df) >= n_samples:
        sampled = product_df.sample(n=n_samples, random_state=42)
    else:
        sampled = product_df  # Take all if less than needed
    df_sampled = pd.concat([df_sampled, sampled], ignore_index=True)

print(f"\nActual sample size: {len(df_sampled):,}")
print(f"\nSample distribution:")
for product, count in df_sampled['standardized_product'].value_counts().items():
    print(f"  {product}: {count:,} ({count/len(df_sampled)*100:.1f}%)")

# ============================================================================
# 3. Text Chunking
# ============================================================================
print("\n[3/5] Implementing text chunking...")

def simple_text_splitter(text, chunk_size=500, chunk_overlap=50):
    """
    Simple text splitter that splits by character count with overlap.
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        chunks.append(text[start:end])
        start = end - chunk_overlap
    
    return chunks

# Chunk all narratives in batches to manage memory
all_chunks = []
chunk_metadata = []

print("Chunking narratives...")
batch_size = 1000
for i in tqdm(range(0, len(df_sampled), batch_size), desc="Chunking batches"):
    batch = df_sampled.iloc[i:i+batch_size]
    for idx, row in batch.iterrows():
        narrative = row['cleaned_narrative']
        if pd.isna(narrative) or narrative == '':
            continue
        
        chunks = simple_text_splitter(narrative, CHUNK_SIZE, CHUNK_OVERLAP)
        
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            chunk_metadata.append({
                'complaint_id': row['Complaint ID'],
                'product': row['standardized_product'],
                'chunk_index': chunk_idx,
                'total_chunks': len(chunks)
            })

print(f"\nTotal chunks created: {len(all_chunks):,}")
print(f"Average chunks per complaint: {len(all_chunks)/len(df_sampled):.2f}")

# ============================================================================
# 4. Generate Embeddings
# ============================================================================
print(f"\n[4/5] Generating embeddings using {EMBEDDING_MODEL}...")

# Use TF-IDF for embeddings (lighter weight, no model download required)
print("Initializing TF-IDF vectorizer...")
vectorizer = TfidfVectorizer(
    max_features=384,  # Similar dimension to all-MiniLM-L6-v2
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

print("Fitting TF-IDF vectorizer and generating embeddings...")
embeddings = vectorizer.fit_transform(all_chunks).toarray()

print(f"\nEmbedding shape: {embeddings.shape}")
print(f"Embedding dimension: {embeddings.shape[1]}")

# Save the vectorizer for later use
with open('vector_store/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print("TF-IDF vectorizer saved to: vector_store/tfidf_vectorizer.pkl")

# ============================================================================
# 5. Create and Save Vector Store
# ============================================================================
print("\n[5/5] Creating FAISS vector store...")

# Create FAISS index
embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)

# Add embeddings to index
index.add(embeddings.astype('float32'))

print(f"FAISS index created with {index.ntotal} vectors")

# Save FAISS index
faiss.write_index(index, 'vector_store/faiss_index.bin')
print("FAISS index saved to: vector_store/faiss_index.bin")

# Save metadata
with open('vector_store/chunk_metadata.pkl', 'wb') as f:
    pickle.dump(chunk_metadata, f)
print("Chunk metadata saved to: vector_store/chunk_metadata.pkl")

# Save chunks
with open('vector_store/chunks.pkl', 'wb') as f:
    pickle.dump(all_chunks, f)
print("Chunks saved to: vector_store/chunks.pkl")

# Save configuration
config = {
    'embedding_model': EMBEDDING_MODEL,
    'chunk_size': CHUNK_SIZE,
    'chunk_overlap': CHUNK_OVERLAP,
    'sample_size': len(df_sampled),
    'total_chunks': len(all_chunks),
    'embedding_dim': embedding_dim,
    'product_distribution': df_sampled['standardized_product'].value_counts().to_dict()
}

with open('vector_store/config.pkl', 'wb') as f:
    pickle.dump(config, f)
print("Configuration saved to: vector_store/config.pkl")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*60)
print("TASK 2 SUMMARY")
print("="*60)
print(f"\n1. Sample size: {len(df_sampled):,} complaints")
print(f"2. Total chunks: {len(all_chunks):,}")
print(f"3. Average chunks per complaint: {len(all_chunks)/len(df_sampled):.2f}")
print(f"4. Embedding model: {EMBEDDING_MODEL}")
print(f"5. Embedding dimension: {embedding_dim}")
print(f"6. Chunk size: {CHUNK_SIZE}")
print(f"7. Chunk overlap: {CHUNK_OVERLAP}")
print(f"\n8. Sample distribution by product:")
for product, count in df_sampled['standardized_product'].value_counts().items():
    print(f"   - {product}: {count:,} ({count/len(df_sampled)*100:.1f}%)")
print("\n9. Files saved:")
print("   - vector_store/faiss_index.bin")
print("   - vector_store/chunk_metadata.pkl")
print("   - vector_store/chunks.pkl")
print("   - vector_store/config.pkl")
print("="*60)

print("\n✓ Task 2 completed successfully!")
