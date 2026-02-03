"""
Dataset helper (optional).

This project ships with a small offline sample dataset in:
  data/amazon_reviews_sample.csv

If you have Kaggle credentials and want the full dataset, use the Kaggle CLI.
Because environments differ (and network may be restricted), this script is a
starter template rather than a one-click downloader.

Kaggle option (recommended):
  1) Install kaggle and authenticate:
       pip install kaggle
       export KAGGLE_USERNAME=...
       export KAGGLE_KEY=...
  2) Download a dataset that contains Amazon reviews (CSV), then place it into data/

UCI / public mirror option:
  - If you have a public URL to a reviews CSV, download it and save as:
      data/amazon_reviews.csv
"""

from __future__ import annotations

from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("This project includes an offline sample dataset already:")
    sample = DATA_DIR / "amazon_reviews_sample.csv"
    print(f"- {sample} (exists={sample.exists()})")

    print("\nTo use a larger dataset:")
    print("- Place your CSV at: data/amazon_reviews.csv")
    print("- Expected columns (any one text column is fine):")
    print("  - reviewText / Text / content / review_body / review")
    print("- Optional label columns:")
    print("  - overall / Score (1-5 star rating) or sentiment (pos/neg/neutral)")


if __name__ == "__main__":
    main()


