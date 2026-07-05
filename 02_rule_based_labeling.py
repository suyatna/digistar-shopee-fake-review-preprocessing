"""Rule-based candidate labeling for Shopee review data.

This script creates weak labels for a subset of clean_review_shopee.csv.
The labels are candidates for manual validation, not final ground truth.

No model training and no final AI Trust Score are produced here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
CLEAN_DIR = PROCESSED_DIR / "01_clean"
LABELING_DIR = PROCESSED_DIR / "02_labeling"
DOCS_DIR = PROCESSED_DIR / "docs"
TRAIN_PATH = CLEAN_DIR / "clean_train_review_only.csv"
REVIEW_PATH = CLEAN_DIR / "clean_review_shopee.csv"

CANDIDATE_PATH = LABELING_DIR / "rule_labeled_review_shopee_candidates.csv"
MANUAL_REVIEW_PATH = LABELING_DIR / "manual_review_candidates.csv"
AUGMENTED_PATH = LABELING_DIR / "augmented_fake_review_dataset_draft.csv"
STRATEGY_PATH = DOCS_DIR / "labeling_strategy.md"

IMPORTANT_COLUMNS = [
    "comment",
    "clean_review",
    "rating",
    "rating_star",
    "word_count",
    "char_count",
    "unique_word_ratio",
    "repeated_word_count",
    "repetition_score",
    "high_rating_short_review",
    "exclamation_count",
    "uppercase_ratio",
    "userid",
    "shop_id",
    "item_id",
    "product_title",
    "ctime",
    "user_review_count",
    "user_avg_rating",
    "user_rating_std",
    "seller_review_count",
    "seller_avg_rating",
    "product_review_count",
    "product_avg_rating",
]

GENERIC_WORDS = {
    "bagus",
    "mantap",
    "mantul",
    "oke",
    "ok",
    "recommended",
    "rekomended",
    "sesuai",
    "cepat",
    "good",
    "nice",
    "keren",
    "sip",
    "top",
    "baik",
    "trusted",
    "aman",
    "work",
}


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return pd.read_csv(path)


def has_col(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns


def numeric(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def text_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    return df[col].fillna("").astype(str)


def first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def quantile_or_default(series: pd.Series, q: float, default: float) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return default
    value = float(clean.quantile(q))
    if np.isnan(value):
        return default
    return value


def count_generic_words(text: str) -> int:
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    return sum(1 for token in tokens if token in GENERIC_WORDS)


def add_group_context(df: pd.DataFrame) -> pd.DataFrame:
    """Add internal helper ratios from real columns only."""
    work = df.copy()
    work["_short_review_flag"] = (numeric(work, "word_count") <= 3).astype(int)
    clean_review = text_series(work, "clean_review")
    work["_empty_review_flag"] = (clean_review.str.strip() == "").astype(int)

    if "clean_review" in work.columns:
        normalized_text = clean_review.str.strip().str.lower()
        work["_clean_review_frequency"] = normalized_text.map(normalized_text.value_counts())
    else:
        work["_clean_review_frequency"] = 1

    if "userid" in work.columns:
        user_group = work.groupby("userid", dropna=False)
        work["_user_unique_text_count"] = user_group["clean_review"].transform("nunique") if "clean_review" in work.columns else 0
        work["_user_text_diversity"] = np.where(
            numeric(work, "user_review_count") > 0,
            work["_user_unique_text_count"] / numeric(work, "user_review_count"),
            1.0,
        )
    else:
        work["_user_text_diversity"] = 1.0

    if "shop_id" in work.columns:
        seller_group = work.groupby("shop_id", dropna=False)
        work["_seller_short_review_ratio"] = seller_group["_short_review_flag"].transform("mean")
        work["_seller_empty_review_ratio"] = seller_group["_empty_review_flag"].transform("mean")
        work["_seller_duplicate_text_ratio"] = seller_group["_clean_review_frequency"].transform(
            lambda values: float((values > 2).mean())
        )
    else:
        work["_seller_short_review_ratio"] = 0.0
        work["_seller_empty_review_ratio"] = 0.0
        work["_seller_duplicate_text_ratio"] = 0.0

    if "item_id" in work.columns:
        product_group = work.groupby("item_id", dropna=False)
        work["_product_short_review_ratio"] = product_group["_short_review_flag"].transform("mean")
        work["_product_empty_review_ratio"] = product_group["_empty_review_flag"].transform("mean")
    else:
        work["_product_short_review_ratio"] = 0.0
        work["_product_empty_review_ratio"] = 0.0

    return work


def build_thresholds(df: pd.DataFrame) -> dict[str, float]:
    rep_q75 = max(quantile_or_default(numeric(df, "repetition_score"), 0.75, 0.05), 0.05)
    rep_q90 = max(quantile_or_default(numeric(df, "repetition_score"), 0.90, 0.12), rep_q75)
    user_q75 = max(quantile_or_default(numeric(df, "user_review_count"), 0.75, 2.0), 2.0)
    user_q90 = max(quantile_or_default(numeric(df, "user_review_count"), 0.90, 6.0), user_q75)
    seller_q75 = max(quantile_or_default(numeric(df, "seller_review_count"), 0.75, 50.0), 10.0)
    product_q75 = max(quantile_or_default(numeric(df, "product_review_count"), 0.75, 20.0), 10.0)
    upper_q95 = max(quantile_or_default(numeric(df, "uppercase_ratio"), 0.95, 0.14), 0.14)
    exclamation_q95 = max(quantile_or_default(numeric(df, "exclamation_count"), 0.95, 1.0), 1.0)

    return {
        "high_rating": 4.0,
        "very_short_words": 3.0,
        "informative_words": 10.0,
        "low_unique_ratio": 0.50,
        "real_min_unique_ratio": 0.70,
        "rep_q75": rep_q75,
        "rep_q90": rep_q90,
        "duplicate_frequency": 3.0,
        "duplicate_frequency_high": 8.0,
        "user_q75": user_q75,
        "user_q90": user_q90,
        "seller_q75": seller_q75,
        "product_q75": product_q75,
        "upper_q95": upper_q95,
        "exclamation_q95": exclamation_q95,
        "seller_short_ratio": 0.40,
        "product_short_ratio": 0.40,
    }


def score_reviews(df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    work = add_group_context(df)

    rating_col = first_existing(work, ["rating_star", "rating"])
    rating = numeric(work, rating_col) if rating_col else pd.Series(np.nan, index=work.index)
    word_count = numeric(work, "word_count")
    unique_ratio = numeric(work, "unique_word_ratio")
    repetition = numeric(work, "repetition_score")
    exclamation = numeric(work, "exclamation_count")
    uppercase = numeric(work, "uppercase_ratio")
    high_short = numeric(work, "high_rating_short_review")
    clean_review = text_series(work, "clean_review")
    review_freq = numeric(work, "_clean_review_frequency", default=1.0)

    scores: list[float] = []
    reasons_all: list[str] = []

    for idx in work.index:
        score = 0.0
        reasons: list[str] = []

        row_rating = rating.loc[idx]
        row_words = word_count.loc[idx]
        row_text = clean_review.loc[idx].strip()
        row_unique = unique_ratio.loc[idx]
        row_rep = repetition.loc[idx]
        row_freq = review_freq.loc[idx]
        generic_count = count_generic_words(row_text)

        if not row_text:
            score += 4.0
            reasons.append("review kosong/tidak ada teks")

        if high_short.loc[idx] == 1:
            score += 2.5
            reasons.append("high_rating_short_review=1")

        if row_words <= thresholds["very_short_words"]:
            if not np.isnan(row_rating) and row_rating >= thresholds["high_rating"]:
                score += 2.0
                reasons.append("rating tinggi tetapi review <=3 kata")
            else:
                score += 1.0
                reasons.append("review <=3 kata")

        if row_rep >= thresholds["rep_q90"] and row_words >= 5:
            score += 1.8
            reasons.append(f"repetition_score >= p90 ({thresholds['rep_q90']:.3f})")
        elif row_rep >= thresholds["rep_q75"] and row_words >= 5:
            score += 1.1
            reasons.append(f"repetition_score >= p75 ({thresholds['rep_q75']:.3f})")

        if row_unique <= thresholds["low_unique_ratio"] and row_words >= 4:
            score += 1.2
            reasons.append("unique_word_ratio rendah")

        if row_freq >= thresholds["duplicate_frequency_high"]:
            score += 2.0
            reasons.append("teks review sama muncul sangat sering")
        elif row_freq >= thresholds["duplicate_frequency"]:
            score += 1.2
            reasons.append("teks review sama muncul berulang")

        if 0 < row_words <= 8 and generic_count >= max(1, min(3, row_words)):
            score += 1.3
            reasons.append("review pendek dan berisi kata umum")

        if not np.isnan(row_rating) and row_rating >= thresholds["high_rating"] and row_words <= 6:
            score += 1.0
            reasons.append("rating tinggi dengan teks minim")

        if exclamation.loc[idx] >= thresholds["exclamation_q95"] and exclamation.loc[idx] > 0:
            score += 0.4
            reasons.append("exclamation_count tinggi")

        if uppercase.loc[idx] >= thresholds["upper_q95"] and uppercase.loc[idx] > 0:
            score += 0.4
            reasons.append("uppercase_ratio tinggi")

        if has_col(work, "userid"):
            user_count = numeric(work, "user_review_count").loc[idx]
            user_avg = numeric(work, "user_avg_rating").loc[idx]
            user_std = numeric(work, "user_rating_std").loc[idx]
            user_diversity = numeric(work, "_user_text_diversity", default=1.0).loc[idx]
            if user_count >= thresholds["user_q90"] and user_avg >= thresholds["high_rating"] and user_std <= 0.2:
                score += 1.4
                reasons.append("user banyak review, rata-rata rating tinggi, variasi rendah")
            elif user_count >= thresholds["user_q75"] and user_avg >= thresholds["high_rating"] and user_std <= 0.2:
                score += 0.8
                reasons.append("user review_count tinggi dibanding user lain")
            if user_count >= thresholds["user_q75"] and user_diversity <= 0.5:
                score += 1.0
                reasons.append("teks user cenderung seragam")

        if has_col(work, "shop_id"):
            seller_count = numeric(work, "seller_review_count").loc[idx]
            seller_avg = numeric(work, "seller_avg_rating").loc[idx]
            seller_short = numeric(work, "_seller_short_review_ratio").loc[idx]
            seller_dup = numeric(work, "_seller_duplicate_text_ratio").loc[idx]
            if seller_count >= thresholds["seller_q75"] and seller_short >= thresholds["seller_short_ratio"]:
                score += 1.0
                reasons.append("seller punya banyak review pendek")
            if seller_count >= thresholds["seller_q75"] and seller_avg >= thresholds["high_rating"] and seller_dup >= 0.25:
                score += 1.0
                reasons.append("seller rating tinggi dengan banyak teks berulang")

        if has_col(work, "item_id"):
            product_count = numeric(work, "product_review_count").loc[idx]
            product_avg = numeric(work, "product_avg_rating").loc[idx]
            product_short = numeric(work, "_product_short_review_ratio").loc[idx]
            if product_count >= thresholds["product_q75"] and product_short >= thresholds["product_short_ratio"]:
                score += 0.8
                reasons.append("produk punya banyak review pendek")
            if product_count >= thresholds["product_q75"] and product_avg >= thresholds["high_rating"] and row_words <= 6:
                score += 0.6
                reasons.append("produk rating tinggi dengan review minim")

        if not reasons:
            reasons.append("tidak ada sinyal suspicious kuat")

        scores.append(round(score, 3))
        reasons_all.append("; ".join(reasons))

    work["rule_suspicious_score"] = scores
    max_score = max(max(scores), 1.0)
    work["rule_confidence_score"] = (work["rule_suspicious_score"] / max_score).clip(0, 1).round(3)
    work["rule_reasons"] = reasons_all

    informative = (
        (word_count >= thresholds["informative_words"])
        & (unique_ratio >= thresholds["real_min_unique_ratio"])
        & (repetition < thresholds["rep_q75"])
        & (review_freq < thresholds["duplicate_frequency"])
        & (clean_review.str.strip() != "")
    )

    suspicious_mask = work["rule_suspicious_score"] >= 4.0
    real_mask = (work["rule_suspicious_score"] <= 1.0) & informative

    work["candidate_category"] = "uncertain"
    work.loc[suspicious_mask, "candidate_category"] = "suspicious_candidate"
    work.loc[real_mask, "candidate_category"] = "real_candidate"

    work["label_candidate"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work.loc[suspicious_mask, "label_candidate"] = 1
    work.loc[real_mask, "label_candidate"] = 0
    work["label_source"] = np.where(
        work["candidate_category"].eq("uncertain"),
        "uncertain_rule_based",
        "rule_based_candidate",
    )

    helper_cols = [col for col in work.columns if col.startswith("_")]
    return work.drop(columns=helper_cols)


def choose_candidate_sample(labeled: pd.DataFrame) -> pd.DataFrame:
    suspicious = labeled[labeled["candidate_category"].eq("suspicious_candidate")].copy()
    real = labeled[labeled["candidate_category"].eq("real_candidate")].copy()

    suspicious = suspicious.sort_values(
        ["rule_suspicious_score", "rule_confidence_score"],
        ascending=[False, False],
    )
    suspicious["_sample_text_key"] = suspicious["clean_review"].fillna("").astype(str).str.strip().str.lower()
    suspicious["_text_rank"] = suspicious.groupby("_sample_text_key").cumcount()
    empty_limit = 50
    repeated_text_limit = 20
    suspicious = suspicious[
        (
            (suspicious["_sample_text_key"].eq("")) &
            (suspicious["_text_rank"] < empty_limit)
        )
        |
        (
            (~suspicious["_sample_text_key"].eq("")) &
            (suspicious["_text_rank"] < repeated_text_limit)
        )
    ].drop(columns=["_sample_text_key", "_text_rank"]).head(250)

    real = real.sort_values(
        ["rule_suspicious_score", "word_count"],
        ascending=[True, False],
    )
    real["_sample_text_key"] = real["clean_review"].fillna("").astype(str).str.strip().str.lower()
    real["_text_rank"] = real.groupby("_sample_text_key").cumcount()
    real = real[real["_text_rank"] < 5].drop(columns=["_sample_text_key", "_text_rank"]).head(250)

    candidates = pd.concat([suspicious, real], ignore_index=True)
    candidates = candidates.sort_values(
        ["label_candidate", "rule_suspicious_score"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return candidates


def build_manual_review_file(candidates: pd.DataFrame) -> pd.DataFrame:
    wanted = [
        "comment",
        "clean_review",
        "rating_star",
        "rating",
        "userid",
        "shop_id",
        "item_id",
        "product_title",
        "word_count",
        "unique_word_ratio",
        "repetition_score",
        "high_rating_short_review",
        "rule_suspicious_score",
        "rule_confidence_score",
        "label_candidate",
        "rule_reasons",
    ]
    cols = [col for col in wanted if col in candidates.columns]
    manual = candidates[cols].copy()
    manual["manual_label"] = ""
    manual["reviewer_notes"] = ""
    return manual


def build_augmented_dataset(train_df: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    train = train_df.copy()
    train["label_source"] = "original_labeled_dataset"
    train["label_quality"] = "ground_truth_initial"

    weak = candidates.copy()
    weak["label_fake"] = weak["label_candidate"].astype("Int64")
    weak["label_source"] = "rule_based_candidate"
    weak["label_quality"] = "weak_label_needs_validation"

    all_columns = list(dict.fromkeys(list(train.columns) + list(weak.columns)))
    train = train.reindex(columns=all_columns)
    weak = weak.reindex(columns=all_columns)
    return pd.concat([train, weak], ignore_index=True)


def md_list(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) if values else "-"


def write_labeling_strategy(
    train_df: pd.DataFrame,
    review_df: pd.DataFrame,
    labeled: pd.DataFrame,
    candidates: pd.DataFrame,
    augmented: pd.DataFrame,
    thresholds: dict[str, float],
    available_columns: list[str],
    missing_columns: list[str],
) -> None:
    counts = labeled["candidate_category"].value_counts()
    suspicious_count = int(counts.get("suspicious_candidate", 0))
    real_count = int(counts.get("real_candidate", 0))
    uncertain_count = int(counts.get("uncertain", 0))

    lines = [
        "# Labeling Strategy - Rule-Based Candidate Labels",
        "",
        "## Tujuan",
        "",
        "File ini menjelaskan cara membuat label kandidat dari `clean_review_shopee.csv`. Label ini dipakai untuk memperluas draft dataset, bukan untuk menggantikan label manusia.",
        "",
        "## Kenapa Label Tambahan Dibutuhkan",
        "",
        f"- Dataset utama awal, `clean_train_review_only.csv`, hanya berisi {len(train_df)} baris berlabel.",
        "- Jumlah itu cukup untuk demo preprocessing, tapi terlalu kecil jika langsung dipakai sebagai dasar model yang kuat.",
        "- `clean_review_shopee.csv` lebih besar, tapi tidak memiliki label fake/original.",
        "- Jadi, rule-based labeling dipakai untuk mengambil kandidat dengan sinyal cukup jelas. Baris abu-abu sengaja dibiarkan tanpa label.",
        "",
        "## Kolom yang Dicek",
        "",
        f"- Kolom tersedia: {md_list(available_columns)}",
        f"- Kolom tidak tersedia: {md_list(missing_columns)}",
        "",
        "## Rule yang Digunakan",
        "",
        "- Review sangat pendek, terutama jika rating tinggi.",
        "- `high_rating_short_review=1`.",
        "- `repetition_score` tinggi berdasarkan persentil data.",
        "- `unique_word_ratio` rendah.",
        "- Teks review sama muncul berulang.",
        "- Review pendek berisi kata umum seperti bagus, mantap, oke, recommended, good, nice.",
        "- `exclamation_count` dan `uppercase_ratio` tinggi sebagai sinyal kecil.",
        "- User dengan banyak review, rata-rata rating tinggi, dan variasi rating rendah.",
        "- Seller atau produk dengan banyak review pendek dan rating tinggi.",
        "",
        "## Threshold",
        "",
        f"- Rating tinggi: >= {thresholds['high_rating']:.0f}",
        f"- Review sangat pendek: <= {thresholds['very_short_words']:.0f} kata",
        f"- Review informatif untuk real candidate: >= {thresholds['informative_words']:.0f} kata",
        f"- `unique_word_ratio` rendah: <= {thresholds['low_unique_ratio']:.2f}",
        f"- `unique_word_ratio` minimal untuk real candidate: >= {thresholds['real_min_unique_ratio']:.2f}",
        f"- `repetition_score` tinggi p75: >= {thresholds['rep_q75']:.3f}",
        f"- `repetition_score` sangat tinggi p90: >= {thresholds['rep_q90']:.3f}",
        f"- Teks duplikat: muncul >= {thresholds['duplicate_frequency']:.0f} kali",
        f"- Teks sangat sering: muncul >= {thresholds['duplicate_frequency_high']:.0f} kali",
        f"- User review_count p75: >= {thresholds['user_q75']:.0f}",
        f"- User review_count p90: >= {thresholds['user_q90']:.0f}",
        f"- Seller review_count p75: >= {thresholds['seller_q75']:.0f}",
        f"- Product review_count p75: >= {thresholds['product_q75']:.0f}",
        f"- `uppercase_ratio` tinggi p95/minimum: >= {thresholds['upper_q95']:.3f}",
        f"- `exclamation_count` tinggi p95/minimum: >= {thresholds['exclamation_q95']:.0f}",
        "",
        "## Hasil Label Kandidat",
        "",
        f"- Total baris `clean_review_shopee.csv`: {len(review_df)}",
        f"- `suspicious_candidate`: {suspicious_count}",
        f"- `real_candidate`: {real_count}",
        f"- `uncertain`: {uncertain_count}",
        f"- Baris masuk `rule_labeled_review_shopee_candidates.csv`: {len(candidates)}",
        f"- Baris masuk `augmented_fake_review_dataset_draft.csv`: {len(augmented)}",
        "",
        "## File Output",
        "",
        "- `processed_data/02_labeling/rule_labeled_review_shopee_candidates.csv`",
        "- `processed_data/02_labeling/manual_review_candidates.csv`",
        "- `processed_data/02_labeling/augmented_fake_review_dataset_draft.csv`",
        "",
        "## Keterbatasan",
        "",
        "- Label rule-based bukan ground truth final.",
        "- Label kandidat perlu dicek manual sebelum dipakai untuk klaim performa model.",
        "- Script tidak menggunakan IP address, login behavior, verified transaction asli, device fingerprint, histori transaksi, atau relasi buyer-seller karena kolom itu tidak tersedia.",
        "- Rule ini menangkap sinyal permukaan. Review pendek tidak otomatis fake, dan review panjang tidak otomatis real.",
        "",
        "## Rekomendasi Langkah Berikutnya",
        "",
        "- Validasi manual minimal 100-200 data kandidat.",
        "- Prioritaskan baris dengan `rule_confidence_score` tinggi dan beberapa contoh `real_candidate`.",
        "- Revisi label jika tim menemukan rule yang terlalu agresif.",
        "- Setelah validasi manual, baru lanjut ke feature extraction dan model baseline minggu berikutnya.",
    ]

    STRATEGY_PATH.write_text("\n".join(lines), encoding="utf-8")


def print_input_summary(train_df: pd.DataFrame, review_df: pd.DataFrame) -> None:
    print("INPUT SUMMARY")
    print(f"- clean_train_review_only.csv shape: {train_df.shape}")
    print(f"- clean_review_shopee.csv shape: {review_df.shape}")
    train_cols = [col for col in IMPORTANT_COLUMNS + ["label_fake", "fakeornot"] if col in train_df.columns]
    review_cols = [col for col in IMPORTANT_COLUMNS if col in review_df.columns]
    print(f"- Kolom penting train: {train_cols}")
    print(f"- Kolom penting review_shopee: {review_cols}")


def print_final_summary(
    review_df: pd.DataFrame,
    labeled: pd.DataFrame,
    candidates: pd.DataFrame,
    augmented: pd.DataFrame,
) -> None:
    counts = labeled["candidate_category"].value_counts()
    print("\nRULE-BASED LABELING SUMMARY")
    print(f"- Jumlah baris clean_review_shopee.csv: {len(review_df)}")
    print(f"- suspicious_candidate: {int(counts.get('suspicious_candidate', 0))}")
    print(f"- real_candidate: {int(counts.get('real_candidate', 0))}")
    print(f"- uncertain: {int(counts.get('uncertain', 0))}")
    print(f"- Kandidat dipilih untuk draft tambahan: {len(candidates)}")
    print(f"- Total augmented draft: {len(augmented)}")
    print("- Output:")
    print(f"  - {CANDIDATE_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {MANUAL_REVIEW_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {AUGMENTED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {STRATEGY_PATH.relative_to(PROJECT_ROOT)}")
    print("- Catatan: label rule-based perlu validasi manual dan bukan ground truth final.")
    print("- Tidak ada training model dan tidak ada final AI Trust Score di script ini.")


def main() -> None:
    PROCESSED_DIR.mkdir(exist_ok=True)
    LABELING_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    train_df = read_csv_required(TRAIN_PATH)
    review_df = read_csv_required(REVIEW_PATH)
    print_input_summary(train_df, review_df)

    available_columns = [col for col in IMPORTANT_COLUMNS if col in review_df.columns]
    missing_columns = [col for col in IMPORTANT_COLUMNS if col not in review_df.columns]
    thresholds = build_thresholds(review_df)

    labeled = score_reviews(review_df, thresholds)
    candidates = choose_candidate_sample(labeled)
    manual_review = build_manual_review_file(candidates)
    augmented = build_augmented_dataset(train_df, candidates)

    candidates.to_csv(CANDIDATE_PATH, index=False)
    manual_review.to_csv(MANUAL_REVIEW_PATH, index=False)
    augmented.to_csv(AUGMENTED_PATH, index=False)

    write_labeling_strategy(
        train_df=train_df,
        review_df=review_df,
        labeled=labeled,
        candidates=candidates,
        augmented=augmented,
        thresholds=thresholds,
        available_columns=available_columns,
        missing_columns=missing_columns,
    )

    print_final_summary(review_df, labeled, candidates, augmented)


if __name__ == "__main__":
    main()
