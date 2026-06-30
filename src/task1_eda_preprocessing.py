"""
Task 1: Exploratory Data Analysis and Data Preprocessing

Performs EDA and preprocessing on the full CFPB consumer complaint dataset and
produces the cleaned/filtered dataset used by the downstream RAG pipeline.

The raw dataset (complaints.csv, ~5 GB / 16M+ rows) is far larger than the
available memory, so the file is streamed in chunks rather than loaded at once.

Outputs (written to data/):
  - product_distribution.png
  - narrative_length_distribution.png
  - narrative_presence.png
  - standardized_product_distribution.png
  - filtered_complaints.csv
  - eda_findings.md
"""

import os
import re
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

RAW_PATH = "complaints.csv"
DATA_DIR = "data"
CHUNK_SIZE = 250_000

# Columns we actually need - reading a subset keeps memory low.
USECOLS = [
    "Complaint ID",
    "Product",
    "Sub-product",
    "Issue",
    "Sub-issue",
    "Consumer complaint narrative",
    "Company",
    "State",
    "Date received",
]

# The challenge targets five product categories. CFPB product labels have
# changed over the years, so several raw labels map onto each target category.
PRODUCT_MAPPING = {
    "Credit card": "Credit card",
    "Credit card or prepaid card": "Credit card",
    "Prepaid card": "Credit card",
    "Payday loan, title loan, or personal loan": "Personal loan",
    "Payday loan, title loan, personal loan, or advance loan": "Personal loan",
    "Payday loan": "Personal loan",
    "Consumer Loan": "Personal loan",
    "Checking or savings account": "Savings account",
    "Bank account or service": "Savings account",
    "Money transfer, virtual currency, or money service": "Money transfers",
    "Money transfers": "Money transfers",
    "Virtual currency": "Money transfers",
}

# "Buy Now, Pay Later (BNPL)" is one of the five target categories but it is not
# a top-level Product in the CFPB export. When present it shows up in the
# Sub-product / Issue text, so detect it there.
BNPL_CATEGORY = "Buy Now, Pay Later (BNPL)"
BNPL_PATTERN = re.compile(r"buy now|pay later|bnpl", re.IGNORECASE)

TARGET_CATEGORIES = [
    "Credit card",
    "Personal loan",
    "Buy Now, Pay Later (BNPL)",
    "Savings account",
    "Money transfers",
]

BOILERPLATE_PATTERNS = [
    r"i am writing to file a complaint",
    r"i am writing to complain",
    r"this complaint is about",
    r"i am submitting this complaint",
    r"i would like to file a complaint",
    r"to whom it may concern",
    r"\[redacted\]",
    r"\bx{2,}\b",  # CFPB masks PII with runs of X (XXXX, XX/XX/XXXX, ...)
]
_COMPILED_BOILERPLATE = [re.compile(p, re.IGNORECASE) for p in BOILERPLATE_PATTERNS]


def clean_text(text):
    """Lowercase, strip CFPB redactions/boilerplate and normalise whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text).lower()
    for pattern in _COMPILED_BOILERPLATE:
        text = pattern.sub(" ", text)
    text = re.sub(r"[^a-z0-9\s.,!?;:'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def standardize_products(frame):
    """Vectorised mapping of complaint rows onto the five target categories.

    Returns a Series of target category labels (NaN where a row matches none).
    BNPL is detected from the Product/Sub-product/Issue text and takes priority.
    """
    mapped = frame["Product"].map(PRODUCT_MAPPING)
    blob = (
        frame["Product"].fillna("")
        + " "
        + frame["Sub-product"].fillna("")
        + " "
        + frame["Issue"].fillna("")
    )
    mapped = mapped.mask(blob.str.contains(BNPL_PATTERN), BNPL_CATEGORY)
    return mapped


def main():
    import matplotlib

    matplotlib.use("Agg")  # headless: render figures to files only
    try:
        plt.style.use("seaborn-v0_8")
    except OSError:
        pass
    sns.set_palette("husl")

    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("TASK 1: EDA AND DATA PREPROCESSING")
    print("=" * 60)

    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Raw dataset '{RAW_PATH}' not found. Download it from "
            "https://files.consumerfinance.gov/ccdb/complaints.csv.zip and unzip "
            "into the project root."
        )

    # ------------------------------------------------------------------
    # Single streaming pass: the raw file (16M+ rows) does not fit in memory,
    # so we aggregate EDA stats and clean + append the filtered subset to the
    # output CSV chunk by chunk, keeping only one chunk resident at a time.
    # ------------------------------------------------------------------
    print("\n[1/5] Streaming, filtering and cleaning dataset in chunks...")
    out_path = f"{DATA_DIR}/filtered_complaints.csv"
    if os.path.exists(out_path):
        os.remove(out_path)

    columns_to_keep = [
        "Complaint ID",
        "Product",
        "standardized_product",
        "Sub-product",
        "Issue",
        "Sub-issue",
        "Consumer complaint narrative",
        "cleaned_narrative",
        "Company",
        "State",
        "Date received",
    ]

    product_counter = Counter()
    std_counter = Counter()
    present_word_counts = []  # word counts for raw non-empty narratives
    cleaned_word_counts = []  # word counts for cleaned, kept narratives
    total_rows = 0
    with_narrative = 0
    kept_rows = 0
    header_written = False

    reader = pd.read_csv(
        RAW_PATH, usecols=USECOLS, dtype=str, chunksize=CHUNK_SIZE, low_memory=False
    )
    for i, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)
        product_counter.update(chunk["Product"].fillna("Unknown").value_counts().to_dict())

        narrative = chunk["Consumer complaint narrative"]
        has_text = narrative.notna() & (narrative.fillna("").str.strip() != "")
        with_narrative += int(has_text.sum())
        present_word_counts.append(
            narrative[has_text].str.split().str.len().to_numpy(dtype=np.int32)
        )

        # Filter: target products + a non-empty narrative, then clean.
        sub = chunk[has_text].copy()
        sub["standardized_product"] = standardize_products(sub)
        sub = sub[sub["standardized_product"].notna()]
        if len(sub):
            sub["cleaned_narrative"] = sub["Consumer complaint narrative"].apply(clean_text)
            sub = sub[sub["cleaned_narrative"].str.strip() != ""]
        if len(sub):
            std_counter.update(sub["standardized_product"].value_counts().to_dict())
            cleaned_word_counts.append(
                sub["cleaned_narrative"].str.split().str.len().to_numpy(dtype=np.int32)
            )
            sub[columns_to_keep].to_csv(
                out_path, mode="a", header=not header_written, index=False
            )
            header_written = True
            kept_rows += len(sub)

        print(f"  chunk {i:>3}: read {total_rows:,} rows, kept {kept_rows:,}", flush=True)

    without_narrative = total_rows - with_narrative
    word_counts = np.concatenate(present_word_counts) if present_word_counts else np.array([])
    cleaned_lengths = (
        np.concatenate(cleaned_word_counts) if cleaned_word_counts else np.array([])
    )
    product_counts = pd.Series(product_counter).sort_values(ascending=False)
    std_counts = pd.Series(std_counter)

    print(f"\nTotal rows: {total_rows:,}")
    print(f"Unique products: {len(product_counts)}")
    print(f"With narrative: {with_narrative:,} ({with_narrative / total_rows * 100:.2f}%)")
    print(f"Without narrative: {without_narrative:,} ({without_narrative / total_rows * 100:.2f}%)")

    # ------------------------------------------------------------------
    # EDA visualisations.
    # ------------------------------------------------------------------
    print("\n[2/5] Generating EDA visualisations...")

    plt.figure(figsize=(14, 8))
    product_counts.head(20).iloc[::-1].plot(kind="barh")
    plt.title("Distribution of Complaints Across Top 20 Products")
    plt.xlabel("Number of Complaints")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{DATA_DIR}/product_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].hist(word_counts, bins=50, range=(0, 500), edgecolor="black", alpha=0.7)
    axes[0].set_title("Distribution of Narrative Word Counts")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[1].boxplot(word_counts, vert=False, showfliers=False)
    axes[1].set_title("Box Plot of Narrative Word Counts")
    axes[1].set_xlabel("Word Count")
    axes[1].set_xlim(0, 500)
    plt.tight_layout()
    plt.savefig(f"{DATA_DIR}/narrative_length_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    bars = [with_narrative, without_narrative]
    plt.bar(["With Narrative", "Without Narrative"], bars, color=["green", "red"])
    plt.title("Complaints With vs Without Narratives")
    plt.ylabel("Number of Complaints")
    for idx, val in enumerate(bars):
        plt.text(idx, val, f"{val:,}\n({val / total_rows * 100:.1f}%)", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(f"{DATA_DIR}/narrative_presence.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # Standardized product distribution (filtered dataset).
    # ------------------------------------------------------------------
    print("\n[3/5] Plotting standardized product distribution...")
    print("\nDistribution by standardized product:")
    for product in TARGET_CATEGORIES:
        print(f"  {product}: {int(std_counts.get(product, 0)):,}")

    plt.figure(figsize=(10, 6))
    std_counts.reindex(TARGET_CATEGORIES).fillna(0).plot(kind="bar")
    plt.title("Distribution of Complaints by Standardized Product Category")
    plt.xlabel("Product Category")
    plt.ylabel("Number of Complaints")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{DATA_DIR}/standardized_product_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n[4/5] Filtered dataset saved: {kept_rows:,} complaints -> {out_path}")

    # ------------------------------------------------------------------
    # EDA findings report.
    # ------------------------------------------------------------------
    print("\n[5/5] Writing EDA findings report...")
    missing_bnpl = int(std_counts.get(BNPL_CATEGORY, 0)) == 0

    lines = [
        "# Task 1 - EDA Findings Summary",
        "",
        f"- **Raw dataset size:** {total_rows:,} complaints across {len(product_counts)} product labels.",
        f"- **Narrative availability:** {with_narrative:,} complaints ({with_narrative / total_rows * 100:.1f}%) "
        f"include a consumer narrative; {without_narrative:,} ({without_narrative / total_rows * 100:.1f}%) do not. "
        "Only complaints with narratives are usable for the RAG pipeline.",
        "- **Most complained-about products:** "
        + ", ".join(f"{p} ({c:,})" for p, c in product_counts.head(5).items())
        + ".",
        f"- **Narrative length:** median {np.median(word_counts):.0f} words, mean {np.mean(word_counts):.0f} words, "
        f"ranging up to {int(word_counts.max()):,}. The distribution is heavily right-skewed - most narratives are "
        "short while a long tail run into the hundreds/thousands of words, which motivates chunking before embedding.",
        f"- **Filtered dataset:** {kept_rows:,} complaints after keeping the five target categories and dropping "
        f"empty narratives (cleaned narrative: median {np.median(cleaned_lengths):.0f} words).",
        "- **Per-category counts (filtered):** "
        + ", ".join(f"{p}: {int(std_counts.get(p, 0)):,}" for p in TARGET_CATEGORIES)
        + ".",
    ]
    if missing_bnpl:
        lines.append(
            "- **Note on BNPL:** the CFPB export has no Buy Now, Pay Later product/sub-product label, so no complaints "
            "match this category in the current data. The pipeline still maps it explicitly so it is captured if CFPB "
            "introduces the label in future refreshes."
        )
    lines.append("")
    with open(f"{DATA_DIR}/eda_findings.md", "w") as fh:
        fh.write("\n".join(lines))

    print("\n" + "=" * 60)
    print("TASK 1 COMPLETE")
    print("=" * 60)
    print(f"Final dataset: {kept_rows:,} complaints")
    print(f"Reports & figures written to {DATA_DIR}/")


if __name__ == "__main__":
    main()
