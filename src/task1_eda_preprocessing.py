"""
Task 1: EDA and Data Preprocessing
This script performs exploratory data analysis and preprocessing on the CFPB complaint dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("="*60)
print("TASK 1: EDA AND DATA PREPROCESSING")
print("="*60)

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# ============================================================================
# 1. Load the Dataset
# ============================================================================
print("\n[1/6] Loading dataset...")
df = pd.read_csv('complaints.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ============================================================================
# 2. Initial EDA
# ============================================================================
print("\n[2/6] Performing Exploratory Data Analysis...")

# 2.1 Analyze Distribution of Complaints Across Products
print("\n--- Product Distribution ---")
product_counts = df['Product'].value_counts()
print(f"Number of unique products: {len(product_counts)}")
print(f"\nTop 20 products by complaint count:")
print(product_counts.head(20))

# Visualize the distribution
plt.figure(figsize=(14, 8))
product_counts.head(20).plot(kind='barh')
plt.title('Distribution of Complaints Across Top 20 Products')
plt.xlabel('Number of Complaints')
plt.ylabel('Product')
plt.tight_layout()
plt.savefig('data/product_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: product_distribution.png")

# 2.2 Calculate and Visualize Consumer Narrative Length
print("\n--- Narrative Length Analysis ---")
df['narrative_word_count'] = df['Consumer complaint narrative'].fillna('').apply(lambda x: len(str(x).split()))

print("Narrative Length Statistics:")
print(df['narrative_word_count'].describe())

# Count very short and very long entries
very_short = (df['narrative_word_count'] <= 10).sum()
very_long = (df['narrative_word_count'] >= 500).sum()
print(f"\nVery short narratives (<=10 words): {very_short}")
print(f"Very long narratives (>=500 words): {very_long}")

# Visualize narrative length distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Histogram
axes[0].hist(df['narrative_word_count'], bins=50, edgecolor='black', alpha=0.7)
axes[0].set_title('Distribution of Narrative Word Counts')
axes[0].set_xlabel('Word Count')
axes[0].set_ylabel('Frequency')
axes[0].set_xlim(0, 500)

# Box plot
axes[1].boxplot(df['narrative_word_count'], vert=False)
axes[1].set_title('Box Plot of Narrative Word Counts')
axes[1].set_xlabel('Word Count')
axes[1].set_xlim(0, 500)

plt.tight_layout()
plt.savefig('data/narrative_length_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: narrative_length_distribution.png")

# 2.3 Count Complaints With and Without Narratives
print("\n--- Narrative Presence ---")
with_narrative = df['Consumer complaint narrative'].notna().sum()
without_narrative = df['Consumer complaint narrative'].isna().sum()
total = len(df)

print(f"Complaints with narrative: {with_narrative} ({with_narrative/total*100:.2f}%)")
print(f"Complaints without narrative: {without_narrative} ({without_narrative/total*100:.2f}%)")

# Visualize
plt.figure(figsize=(8, 6))
plt.bar(['With Narrative', 'Without Narrative'], [with_narrative, without_narrative], color=['green', 'red'])
plt.title('Complaints With vs Without Narratives')
plt.ylabel('Number of Complaints')
for i, v in enumerate([with_narrative, without_narrative]):
    plt.text(i, v, f'{v:,}\n({v/total*100:.1f}%)', ha='center', va='bottom')
plt.tight_layout()
plt.savefig('data/narrative_presence.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: narrative_presence.png")

# ============================================================================
# 3. Filter the Dataset
# ============================================================================
print("\n[3/6] Filtering dataset...")

# 3.1 Retain Only Records for Specified Products
# The task requires filtering for: Credit Card, Personal Loan, Savings Account, Money Transfer
product_mapping = {
    'Credit card': 'Credit Card',
    'Credit card or prepaid card': 'Credit Card',
    'Payday loan, title loan, or personal loan': 'Personal Loan',
    'Payday loan, title loan, personal loan, or advance loan': 'Personal Loan',
    'Consumer Loan': 'Personal Loan',
    'Checking or savings account': 'Savings Account',
    'Bank account or service': 'Savings Account',
    'Money transfer, virtual currency, or money service': 'Money Transfer',
    'Money transfers': 'Money Transfer'
}

df_filtered = df[df['Product'].isin(product_mapping.keys())].copy()
print(f"Complaints after product filtering: {len(df_filtered)}")
print(f"\nDistribution of filtered products:")
print(df_filtered['Product'].value_counts())

# 3.2 Remove Records with Empty Consumer Complaint Narrative Fields
df_filtered = df_filtered[df_filtered['Consumer complaint narrative'].notna()].copy()
df_filtered = df_filtered[df_filtered['Consumer complaint narrative'].str.strip() != ''].copy()

print(f"\nComplaints after removing empty narratives: {len(df_filtered)}")
print(f"\nDistribution by product after filtering:")
print(df_filtered['Product'].value_counts())

# ============================================================================
# 4. Clean the Text Narratives
# ============================================================================
print("\n[4/6] Cleaning text narratives...")

# Define boilerplate text patterns to remove
boilerplate_patterns = [
    r'i am writing to file a complaint',
    r'i am writing to complain',
    r'this complaint is about',
    r'i am submitting this complaint',
    r'i would like to file a complaint',
    r'\[\s*\]',  # Remove text in brackets
    r'\[redacted\]',
    r'xx+\b',  # Remove patterns like XXX
]

def clean_text(text):
    """
    Clean the text narrative by:
    1. Converting to lowercase
    2. Removing special characters (keeping letters, numbers, and basic punctuation)
    3. Removing boilerplate text
    4. Removing extra whitespace
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove boilerplate patterns
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    # Remove special characters but keep letters, numbers, and basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:-]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Apply cleaning to narratives
df_filtered['cleaned_narrative'] = df_filtered['Consumer complaint narrative'].apply(clean_text)

# Remove any empty narratives after cleaning
df_filtered = df_filtered[df_filtered['cleaned_narrative'].str.strip() != ''].copy()

print(f"Complaints after cleaning and removing empty narratives: {len(df_filtered)}")
print(f"\nSample cleaned narrative:")
print(df_filtered['cleaned_narrative'].iloc[0][:500])

# Add standardized product category
df_filtered['standardized_product'] = df_filtered['Product'].map(product_mapping)

print(f"\nDistribution by standardized product:")
print(df_filtered['standardized_product'].value_counts())

# Visualize
plt.figure(figsize=(10, 6))
df_filtered['standardized_product'].value_counts().plot(kind='bar')
plt.title('Distribution of Complaints by Standardized Product Category')
plt.xlabel('Product Category')
plt.ylabel('Number of Complaints')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('data/standardized_product_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: standardized_product_distribution.png")

# ============================================================================
# 5. Save the Cleaned and Filtered Dataset
# ============================================================================
print("\n[5/6] Saving cleaned dataset...")

# Select relevant columns for the final dataset
columns_to_keep = [
    'Complaint ID',
    'Product',
    'standardized_product',
    'Sub-product',
    'Issue',
    'Sub-issue',
    'Consumer complaint narrative',
    'cleaned_narrative',
    'Company',
    'State',
    'Date received'
]

df_final = df_filtered[columns_to_keep].copy()

# Save to CSV
df_final.to_csv('data/filtered_complaints.csv', index=False)

print(f"Final dataset saved with {len(df_final)} complaints")
print(f"\nFinal dataset shape: {df_final.shape}")
print(f"Final dataset columns: {df_final.columns.tolist()}")

# ============================================================================
# 6. Summary Statistics for Report
# ============================================================================
print("\n[6/6] Generating summary statistics...")
print("="*60)
print("TASK 1 EDA SUMMARY")
print("="*60)
print(f"\n1. Original dataset size: {len(df):,} complaints")
print(f"2. Number of unique products in original dataset: {len(df['Product'].unique())}")
print(f"3. Complaints with narratives: {with_narrative:,} ({with_narrative/len(df)*100:.1f}%)")
print(f"4. Complaints without narratives: {without_narrative:,} ({without_narrative/len(df)*100:.1f}%)")
print(f"\n5. After filtering for target products: {len(df[df['Product'].isin(product_mapping.keys())]):,} complaints")
print(f"6. After removing empty narratives: {len(df_filtered):,} complaints")
print(f"\n7. Final dataset size: {len(df_final):,} complaints")
print(f"\n8. Distribution by standardized product:")
for product, count in df_final['standardized_product'].value_counts().items():
    print(f"   - {product}: {count:,} ({count/len(df_final)*100:.1f}%)")
print(f"\n9. Average narrative length: {df_final['cleaned_narrative'].str.split().str.len().mean():.1f} words")
print(f"10. Median narrative length: {df_final['cleaned_narrative'].str.split().str.len().median():.1f} words")
print("="*60)

print("\n✓ Task 1 completed successfully!")
print("✓ Cleaned dataset saved to: data/filtered_complaints.csv")
print("✓ Visualizations saved to: data/ directory")
