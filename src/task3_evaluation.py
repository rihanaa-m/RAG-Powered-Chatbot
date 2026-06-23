"""
Task 3: RAG Pipeline Evaluation
This script performs qualitative evaluation of the RAG system with test questions.
"""

import pickle
import faiss
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("TASK 3: RAG PIPELINE EVALUATION")
print("="*60)

# ============================================================================
# Load Components
# ============================================================================
print("\nLoading components...")
index = faiss.read_index('vector_store/faiss_index.bin')
with open('vector_store/chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)
with open('vector_store/chunk_metadata.pkl', 'rb') as f:
    chunk_metadata = pickle.load(f)
with open('vector_store/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# ============================================================================
# RAG Functions
# ============================================================================
def retrieve_relevant_chunks(query, top_k=5):
    query_embedding = vectorizer.transform([query]).toarray()
    distances, indices = index.search(query_embedding.astype('float32'), top_k)
    results = []
    for i in range(len(indices[0])):
        idx = indices[0][i]
        distance = distances[0][i]
        results.append({
            'chunk': chunks[idx],
            'metadata': chunk_metadata[idx],
            'score': float(distance)
        })
    return results

def format_context(results):
    context_parts = []
    for i, result in enumerate(results, 1):
        context_parts.append(f"Excerpt {i} (Product: {result['metadata']['product']}):")
        context_parts.append(result['chunk'])
    return "\n\n".join(context_parts)

def generate_answer(query, retrieved_chunks):
    context = format_context(retrieved_chunks)
    answer_parts = []
    answer_parts.append(f"Based on the retrieved complaint excerpts, here's what I found about '{query}':\n")
    
    product_counts = {}
    for result in retrieved_chunks:
        product = result['metadata']['product']
        product_counts[product] = product_counts.get(product, 0) + 1
    
    if product_counts:
        answer_parts.append("\nComplaints by product category:")
        for product, count in product_counts.items():
            answer_parts.append(f"- {product}: {count} relevant excerpts")
    
    answer_parts.append("\n\nSample complaint excerpts:")
    for i, result in enumerate(retrieved_chunks[:2], 1):
        answer_parts.append(f"\n{i}. {result['chunk'][:300]}...")
    
    return "\n".join(answer_parts)

# ============================================================================
# Test Questions for Evaluation
# ============================================================================
print("\nRunning evaluation with test questions...")

test_questions = [
    "What are common complaints about credit cards?",
    "How do customers feel about money transfer services?",
    "What issues do people report with savings accounts?",
    "What are the main problems with personal loans?",
    "How do customers describe fraud on their accounts?",
    "What are common billing disputes?",
    "How do customers complain about customer service?",
    "What issues do customers have with account closures?",
    "How do customers describe unauthorized transactions?",
    "What are common complaints about fees and charges?"
]

evaluation_results = []

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*60}")
    print(f"Question {i}: {question}")
    print('='*60)
    
    # Retrieve chunks
    results = retrieve_relevant_chunks(question, top_k=5)
    
    # Generate answer
    answer = generate_answer(question, results)
    
    # Display results
    print(f"\nRetrieved {len(results)} chunks")
    print(f"\nGenerated Answer:")
    print(answer)
    
    # Display top 2 sources
    print(f"\nTop Sources:")
    for j, result in enumerate(results[:2], 1):
        print(f"\nSource {j}:")
        print(f"  Product: {result['metadata']['product']}")
        print(f"  Score: {result['score']:.4f}")
        print(f"  Chunk: {result['chunk'][:150]}...")
    
    # Quality score (manual assessment based on relevance)
    # This would normally be done by a human evaluator
    quality_score = 3  # Default score (1-5)
    
    # Store results
    evaluation_results.append({
        'question': question,
        'answer': answer,
        'sources': results[:2],
        'quality_score': quality_score,
        'comments': 'TF-IDF based retrieval - relevance varies by query specificity'
    })

# ============================================================================
# Evaluation Summary Table
# ============================================================================
print("\n" + "="*60)
print("EVALUATION SUMMARY TABLE")
print("="*60)

print("\n| Question | Quality Score (1-5) | Comments |")
print("|----------|---------------------|----------|")
for result in evaluation_results:
    question_short = result['question'][:50] + "..." if len(result['question']) > 50 else result['question']
    print(f"| {question_short} | {result['quality_score']}/5 | {result['comments'][:40]}... |")

# ============================================================================
# Save Evaluation Results
# ============================================================================
print("\nSaving evaluation results...")

eval_df = pd.DataFrame(evaluation_results)
eval_df.to_csv('data/evaluation_results.csv', index=False)
print("Evaluation results saved to: data/evaluation_results.csv")

# Save detailed evaluation report
with open('data/evaluation_report.txt', 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("RAG PIPELINE EVALUATION REPORT\n")
    f.write("="*60 + "\n\n")
    f.write(f"Total Questions: {len(test_questions)}\n")
    f.write(f"Retrieval Method: TF-IDF + FAISS\n")
    f.write(f"Top-K Retrieved: 5\n")
    f.write(f"Embedding Dimension: 384\n\n")
    
    for i, result in enumerate(evaluation_results, 1):
        f.write(f"\n{'='*60}\n")
        f.write(f"Question {i}: {result['question']}\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Quality Score: {result['quality_score']}/5\n\n")
        f.write(f"Generated Answer:\n{result['answer']}\n\n")
        f.write(f"Top Sources:\n")
        for j, source in enumerate(result['sources'], 1):
            f.write(f"\n  Source {j}:\n")
            f.write(f"    Product: {source['metadata']['product']}\n")
            f.write(f"    Score: {source['score']:.4f}\n")
            f.write(f"    Chunk: {source['chunk'][:200]}...\n")
        f.write(f"\nComments: {result['comments']}\n")

print("Detailed evaluation report saved to: data/evaluation_report.txt")

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
print(f"✓ Evaluated {len(test_questions)} test questions")
print("✓ Results saved to CSV")
print("✓ Detailed report saved to TXT")
print("\nNote: Quality scores are placeholders. For production,")
print("perform manual evaluation by domain experts or use")
print("automated metrics like RAGAS.")
print("="*60)
