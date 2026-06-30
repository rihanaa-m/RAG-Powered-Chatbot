# Intelligent Complaint Analysis for Financial Services

A Retrieval-Augmented Generation (RAG) chatbot that helps CrediTrust teams
understand customer pain points from CFPB consumer complaint narratives.

10 Academy KAIM Week 8 challenge.

## Project structure

```
src/
  task1_eda_preprocessing.py   # EDA + cleaning -> data/filtered_complaints.csv
  task2_chunking_embedding.py  # chunking, embeddings, vector store
  task3_rag_pipeline.py        # retrieval + generation
  task3_evaluation.py          # qualitative evaluation
notebooks/
  task1_eda_preprocessing.ipynb
app.py                         # chat UI
data/                          # generated figures, reports, filtered dataset
vector_store/                  # FAISS index + metadata
```

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn faiss-cpu tqdm
```

Download the raw CFPB dataset into the project root (it is git-ignored, ~5 GB):

```bash
curl -o complaints.csv.zip https://files.consumerfinance.gov/ccdb/complaints.csv.zip
unzip complaints.csv.zip
```

## Task 1 - EDA & Preprocessing

```bash
python src/task1_eda_preprocessing.py
```

The raw file has 16M+ rows and does not fit in memory, so it is streamed in
chunks: EDA statistics are aggregated and the filtered subset is cleaned and
appended to `data/filtered_complaints.csv` one chunk at a time.

Steps performed:

- EDA: product distribution, narrative word-count distribution, and the share of
  complaints with vs without a narrative.
- Filter to the five target products (Credit card, Personal loan, Buy Now Pay
  Later (BNPL), Savings account, Money transfers) and drop empty narratives.
- Clean narratives: lowercase, strip CFPB `XXXX` redactions and boilerplate
  ("I am writing to file a complaint...", etc.), and normalise whitespace.

### Key findings

- **16,366,034** complaints across 24 product labels. Only **3,811,619
  (23.3%)** include a consumer narrative; the other 76.7% have no free-text and
  are unusable for retrieval.
- Complaint volume is dominated by credit reporting, debt collection and
  mortgages.
- Narrative length is heavily right-skewed: median **117** words, mean **177**,
  up to **6,469** words. The long tail motivates chunking before embedding.
- After filtering to the five target products and dropping empty narratives,
  **605,176** complaints remain (Credit card 242,445; Savings account 197,030;
  Money transfers 120,049; Personal loan 45,652).
- **BNPL:** the CFPB export has no Buy Now, Pay Later product/sub-product label,
  so it has zero records here. The pipeline still maps it explicitly (detected
  from text) so it is picked up if CFPB adds the label later.

Full summary: `data/eda_findings.md`. Figures in `data/*.png`.
