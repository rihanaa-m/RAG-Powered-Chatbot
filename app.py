"""
Task 4: Interactive Chat Interface
Streamlit application for the RAG-powered complaint analysis system.
"""

import streamlit as st
import pickle
import faiss
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="CFPB Complaint RAG Assistant",
    page_icon="💳",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .answer-box {
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Load Components (cached for performance)
# ============================================================================
@st.cache_resource
def load_components():
    """Load vector store components."""
    index = faiss.read_index('vector_store/faiss_index.bin')
    with open('vector_store/chunks.pkl', 'rb') as f:
        chunks = pickle.load(f)
    with open('vector_store/chunk_metadata.pkl', 'rb') as f:
        chunk_metadata = pickle.load(f)
    with open('vector_store/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return index, chunks, chunk_metadata, vectorizer

# Load components
index, chunks, chunk_metadata, vectorizer = load_components()

# ============================================================================
# RAG Functions
# ============================================================================
def retrieve_relevant_chunks(query, top_k=5):
    """Retrieve relevant chunks for a query."""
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

def generate_answer(query, retrieved_chunks):
    """Generate answer based on retrieved chunks."""
    answer_parts = []
    answer_parts.append(f"Based on the retrieved complaint excerpts, here's what I found about '{query}':\n")
    
    product_counts = {}
    for result in retrieved_chunks:
        product = result['metadata']['product']
        product_counts[product] = product_counts.get(product, 0) + 1
    
    if product_counts:
        answer_parts.append("\n**Complaints by product category:**")
        for product, count in product_counts.items():
            answer_parts.append(f"- {product}: {count} relevant excerpts")
    
    answer_parts.append("\n\n**Sample complaint excerpts:**")
    for i, result in enumerate(retrieved_chunks[:3], 1):
        answer_parts.append(f"\n{i}. {result['chunk'][:300]}...")
    
    answer_parts.append("\n\n*Note: This is a demonstration using TF-IDF embeddings. For production use, integrate with an LLM API.*")
    
    return "\n".join(answer_parts)

# ============================================================================
# Session State
# ============================================================================
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# ============================================================================
# UI Layout
# ============================================================================
st.markdown('<div class="main-header">💳 CFPB Complaint RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask questions about customer complaints across Credit Cards, Personal Loans, Savings Accounts, and Money Transfers</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("""
    This RAG-powered assistant analyzes CFPB consumer complaints to help you understand common issues across financial products.
    
    **Features:**
    - Semantic search through 27,000+ complaint chunks
    - Source transparency with retrieved excerpts
    - Product category filtering
    
    **Technology:**
    - TF-IDF embeddings (384 dimensions)
    - FAISS vector similarity search
    - Streamlit interface
    """)
    
    st.header("Statistics")
    st.metric("Total Chunks", len(chunks))
    st.metric("Embedding Dim", 384)
    st.metric("Products", 4)
    
    st.header("Actions")
    if st.button("Clear Conversation"):
        st.session_state.chat_history = []
        st.rerun()

# Main chat interface
col1, col2 = st.columns([3, 1])

with col1:
    # Chat input
    user_query = st.text_input(
        "Ask a question about customer complaints:",
        placeholder="e.g., What are common complaints about credit cards?",
        key="query_input"
    )
    
    submit_button = st.button("Ask", type="primary", use_container_width=True)

# Process query
if submit_button and user_query:
    with st.spinner("Searching complaint database..."):
        # Retrieve chunks
        retrieved_chunks = retrieve_relevant_chunks(user_query, top_k=5)
        
        # Generate answer
        answer = generate_answer(user_query, retrieved_chunks)
        
        # Add to chat history
        st.session_state.chat_history.append({
            'question': user_query,
            'answer': answer,
            'sources': retrieved_chunks
        })

# Display chat history
if st.session_state.chat_history:
    st.markdown("---")
    st.markdown("### Conversation History")
    
    for i, chat in enumerate(reversed(st.session_state.chat_history), 1):
        st.markdown(f"**Q{i}:** {chat['question']}")
        st.markdown(f'<div class="answer-box">{chat["answer"]}</div>', unsafe_allow_html=True)
        
        # Display sources
        with st.expander(f"View Sources (Top 3)", expanded=False):
            for j, source in enumerate(chat['sources'][:3], 1):
                st.markdown(f'<div class="source-box">', unsafe_allow_html=True)
                st.markdown(f"**Source {j}**")
                st.markdown(f"- **Product:** {source['metadata']['product']}")
                st.markdown(f"- **Score:** {source['score']:.4f}")
                st.markdown(f"- **Chunk:** {source['chunk'][:400]}...")
                st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")

# Example questions
st.markdown("### Example Questions")
example_questions = [
    "What are common complaints about credit cards?",
    "How do customers feel about money transfer services?",
    "What issues do people report with savings accounts?",
    "What are the main problems with personal loans?",
    "How do customers describe fraud on their accounts?",
    "What are common billing disputes?",
]

cols = st.columns(3)
for i, question in enumerate(example_questions):
    with cols[i % 3]:
        if st.button(question, key=f"example_{i}", use_container_width=True):
            st.session_state.query_input = question
            st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem;'>
    Built for 10 Academy KAIM 9 - Week 7 Challenge | RAG-Powered Chatbot
</div>
""", unsafe_allow_html=True)
