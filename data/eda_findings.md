# Task 1 - EDA Findings Summary

- **Raw dataset size:** 16,366,034 complaints across 24 product labels.
- **Narrative availability:** 3,811,619 complaints (23.3%) include a consumer narrative; 12,554,415 (76.7%) do not. Only complaints with narratives are usable for the RAG pipeline.
- **Most complained-about products:** Credit reporting or other personal consumer reports (10,908,494), Credit reporting, credit repair services, or other personal consumer reports (2,163,771), Debt collection (1,149,367), Mortgage (454,010), Checking or savings account (378,673).
- **Narrative length:** median 117 words, mean 177 words, ranging up to 6,469. The distribution is heavily right-skewed - most narratives are short while a long tail run into the hundreds/thousands of words, which motivates chunking before embedding.
- **Filtered dataset:** 605,176 complaints after keeping the five target categories and dropping empty narratives (cleaned narrative: median 139 words).
- **Per-category counts (filtered):** Credit card: 242,445, Personal loan: 45,652, Buy Now, Pay Later (BNPL): 0, Savings account: 197,030, Money transfers: 120,049.
- **Note on BNPL:** the CFPB export has no Buy Now, Pay Later product/sub-product label, so no complaints match this category in the current data. The pipeline still maps it explicitly so it is captured if CFPB introduces the label in future refreshes.
