"""Create final processing handoff datasets for the modeling engineer.

Outputs:
- balanced_1568.csv: main recommended dataset, balanced labels.
- extended_2544.csv: all rule-based candidates, unbalanced.
- uncertain_pool.csv: uncertain rows for future curation, not training.

No model training is done here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
CLEAN_DIR = PROCESSED_DIR / "01_clean"
HANDOFF_DIR = PROCESSED_DIR / "06_handoff"
DOCS_DIR = PROCESSED_DIR / "docs"

REVIEW_PATH = CLEAN_DIR / "clean_review_shopee.csv"
RULE_SCRIPT_PATH = PROJECT_ROOT / "02_rule_based_labeling.py"

BALANCED_PATH = HANDOFF_DIR / "balanced_1568.csv"
EXTENDED_PATH = HANDOFF_DIR / "extended_2544.csv"
UNCERTAIN_PATH = HANDOFF_DIR / "uncertain_pool.csv"
DATA_DICTIONARY_PATH = HANDOFF_DIR / "data_dictionary_compact.md"
SPLIT_RECOMMENDATION_PATH = HANDOFF_DIR / "split_recommendation.md"
HANDOFF_SUMMARY_PATH = HANDOFF_DIR / "processing_handoff_summary.md"

FEATURE_COLUMNS = [
    "final_label",
    "label_fake",
    "label_source",
    "label_quality",
    "candidate_category",
    "comment",
    "clean_review",
    "rating",
    "rating_star",
    "userid",
    "shop_id",
    "item_id",
    "product_title",
    "ctime",
    "char_count",
    "word_count",
    "unique_word_count",
    "unique_word_ratio",
    "repeated_word_count",
    "repetition_score",
    "exclamation_count",
    "uppercase_ratio",
    "high_rating_short_review",
    "user_review_count",
    "user_avg_rating",
    "user_rating_std",
    "seller_review_count",
    "seller_avg_rating",
    "product_review_count",
    "product_avg_rating",
    "is_empty_review",
]

UNCERTAIN_COLUMNS = [
    "candidate_category",
    "label_source",
    "comment",
    "clean_review",
    "rating",
    "rating_star",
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
    "rule_reasons",
    "is_empty_review",
    "manual_label",
    "curator_notes",
]

NUMERIC_FILL_ZERO = [
    "char_count",
    "word_count",
    "unique_word_count",
    "unique_word_ratio",
    "repeated_word_count",
    "repetition_score",
    "exclamation_count",
    "uppercase_ratio",
    "high_rating_short_review",
    "user_review_count",
    "user_avg_rating",
    "user_rating_std",
    "seller_review_count",
    "seller_avg_rating",
    "product_review_count",
    "product_avg_rating",
    "rule_suspicious_score",
    "rule_confidence_score",
]
ID_COLUMNS = ["userid", "shop_id", "item_id", "ctime"]
TEXT_COLUMNS = ["comment", "clean_review", "product_title", "rule_reasons"]


def load_rule_module() -> Any:
    spec = importlib.util.spec_from_file_location("rule_labeling", RULE_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal load {RULE_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return pd.read_csv(path)


def fill_common(data: pd.DataFrame) -> pd.DataFrame:
    output = data.copy()

    if "label_candidate" in output.columns:
        output["final_label"] = pd.to_numeric(output["label_candidate"], errors="coerce").astype("Int64")
        output["label_fake"] = output["final_label"]
    output["label_quality"] = "processing_final_draft_rule_label"
    output["label_source"] = "rule_based_candidate"

    for col in NUMERIC_FILL_ZERO:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce").fillna(0)

    for col in ID_COLUMNS:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce").fillna(-1)

    for col in TEXT_COLUMNS:
        if col in output.columns:
            fill_value = "[NO_REVIEW_TEXT]" if col in ["comment", "clean_review"] else "[UNKNOWN]"
            output[col] = output[col].fillna(fill_value).astype(str)
            if col in ["comment", "clean_review"]:
                output.loc[output[col].str.strip().eq(""), col] = "[NO_REVIEW_TEXT]"

    if "clean_review" in output.columns:
        output["is_empty_review"] = output["clean_review"].eq("[NO_REVIEW_TEXT]").astype(int)
    else:
        output["is_empty_review"] = 0

    return output


def select_diverse_suspicious(suspicious: pd.DataFrame, n: int) -> pd.DataFrame:
    ranked = suspicious.sort_values(
        ["rule_suspicious_score", "rule_confidence_score"],
        ascending=[False, False],
    ).copy()
    ranked["_text_key"] = ranked["clean_review"].fillna("").astype(str).str.strip().str.lower()
    ranked["_text_rank"] = ranked.groupby("_text_key").cumcount()

    # Keep blank reviews as a signal, but do not let them dominate the main dataset.
    first_pass = ranked[
        ((ranked["_text_key"].eq("")) & (ranked["_text_rank"] < 120))
        |
        ((~ranked["_text_key"].eq("")) & (ranked["_text_rank"] < 30))
    ].copy()

    selected = first_pass.head(n)
    if len(selected) < n:
        remaining = ranked.drop(index=selected.index)
        selected = pd.concat([selected, remaining.head(n - len(selected))])

    return selected.drop(columns=["_text_key", "_text_rank"]).head(n).copy()


def compact_training_frame(data: pd.DataFrame) -> pd.DataFrame:
    output = fill_common(data)
    cols = [col for col in FEATURE_COLUMNS if col in output.columns]
    return output[cols].reset_index(drop=True)


def compact_uncertain_frame(data: pd.DataFrame) -> pd.DataFrame:
    output = fill_common(data)
    output["label_source"] = "uncertain_rule_based"
    output["manual_label"] = "UNREVIEWED"
    output["curator_notes"] = "[ADD_NOTES]"
    cols = [col for col in UNCERTAIN_COLUMNS if col in output.columns]
    return output[cols].reset_index(drop=True)


def write_data_dictionary() -> None:
    lines = [
        "# Data Dictionary - Handoff Dataset",
        "",
        "| Kolom | Arti | Dipakai sebagai fitur? |",
        "|---|---|---|",
        "| `final_label` | Label target: 0 real/original, 1 suspicious/fake-like | Target, bukan fitur |",
        "| `label_fake` | Salinan target agar kompatibel dengan pipeline sebelumnya | Target, bukan fitur |",
        "| `label_source` | Asal label | Metadata, jangan jadi fitur |",
        "| `label_quality` | Kualitas label, misalnya rule label draft | Metadata, jangan jadi fitur |",
        "| `candidate_category` | Kategori hasil rule: suspicious/real | Metadata, jangan jadi fitur |",
        "| `comment` | Review asli | Fitur teks opsional |",
        "| `clean_review` | Review hasil preprocessing | Fitur teks utama |",
        "| `rating` / `rating_star` | Rating review | Fitur numerik |",
        "| `userid`, `shop_id`, `item_id` | ID user, seller, produk | Untuk group split/agregat, hati-hati leakage |",
        "| `product_title` | Nama produk | Fitur teks opsional |",
        "| `ctime` | Timestamp review jika tersedia | Fitur waktu opsional |",
        "| `char_count`, `word_count` | Panjang review | Fitur numerik |",
        "| `unique_word_count`, `unique_word_ratio` | Variasi kata | Fitur numerik |",
        "| `repeated_word_count`, `repetition_score` | Repetisi kata | Fitur numerik |",
        "| `exclamation_count`, `uppercase_ratio` | Sinyal gaya penulisan | Fitur numerik |",
        "| `high_rating_short_review` | Flag rating tinggi + review pendek | Fitur numerik |",
        "| `user_*`, `seller_*`, `product_*` | Agregat reviewer/seller/produk dari data publik | Fitur numerik, validasi split perlu hati-hati |",
        "| `is_empty_review` | 1 jika review kosong diganti marker | Fitur metadata opsional |",
    ]
    DATA_DICTIONARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_split_recommendation() -> None:
    lines = [
        "# Split Recommendation",
        "",
        "Rekomendasi utama untuk baseline:",
        "",
        "1. Gunakan `balanced_1568.csv` sebagai dataset utama.",
        "2. Lakukan stratified split berdasarkan `final_label`.",
        "3. Untuk validasi yang lebih jujur, coba group split berdasarkan `userid`, `shop_id`, atau `item_id`.",
        "",
        "Kolom yang jangan dipakai sebagai fitur model:",
        "",
        "- `final_label`",
        "- `label_fake`",
        "- `label_source`",
        "- `label_quality`",
        "- `candidate_category`",
        "",
        "Catatan: `extended_2544.csv` boleh dipakai untuk eksperimen tambahan, tapi distribusi labelnya tidak seimbang. `uncertain_pool.csv` jangan masuk training sebelum dikurasi.",
    ]
    SPLIT_RECOMMENDATION_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_handoff_summary(
    balanced: pd.DataFrame,
    extended: pd.DataFrame,
    uncertain: pd.DataFrame,
    full_labeled: pd.DataFrame,
) -> None:
    counts = full_labeled["candidate_category"].value_counts().to_dict()
    lines = [
        "# Processing Handoff Summary",
        "",
        "Paket ini adalah hasil processing untuk engineer modeling. Tidak ada training model di tahap ini.",
        "",
        "## File Utama",
        "",
        "- `processed_data/06_handoff/balanced_1568.csv`",
        "- `processed_data/06_handoff/extended_2544.csv`",
        "- `processed_data/06_handoff/uncertain_pool.csv`",
        "- `processed_data/06_handoff/data_dictionary_compact.md`",
        "- `processed_data/06_handoff/split_recommendation.md`",
        "",
        "## Distribusi Kandidat dari Full Review Shopee",
        "",
        f"- suspicious_candidate: {int(counts.get('suspicious_candidate', 0))}",
        f"- real_candidate: {int(counts.get('real_candidate', 0))}",
        f"- uncertain: {int(counts.get('uncertain', 0))}",
        "",
        "## Dataset Handoff",
        "",
        f"- `balanced_1568.csv`: {len(balanced)} baris, label { {str(k): int(v) for k, v in balanced['final_label'].value_counts().to_dict().items()} }, missing {int(balanced.isna().sum().sum())}",
        f"- `extended_2544.csv`: {len(extended)} baris, label { {str(k): int(v) for k, v in extended['final_label'].value_counts().to_dict().items()} }, missing {int(extended.isna().sum().sum())}",
        f"- `uncertain_pool.csv`: {len(uncertain)} baris, missing {int(uncertain.isna().sum().sum())}",
        "",
        "## Rekomendasi",
        "",
        "Gunakan `balanced_1568.csv` untuk baseline utama. Pakai `extended_2544.csv` hanya sebagai eksperimen tambahan karena tidak seimbang. Pakai `uncertain_pool.csv` untuk kurasi lanjutan, bukan training.",
        "",
        "## Keterbatasan",
        "",
        "- Label tambahan masih rule-based candidate.",
        "- Tidak ada data internal Shopee seperti IP address, login behavior, verified transaction asli, device fingerprint, histori transaksi, atau relasi buyer-seller.",
        "- Jangan klaim ini sebagai ground truth production.",
    ]
    HANDOFF_SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    HANDOFF_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    rule_module = load_rule_module()
    review_df = read_csv_required(REVIEW_PATH)
    thresholds = rule_module.build_thresholds(review_df)
    full_labeled = rule_module.score_reviews(review_df, thresholds)

    suspicious = full_labeled[full_labeled["candidate_category"].eq("suspicious_candidate")].copy()
    real = full_labeled[full_labeled["candidate_category"].eq("real_candidate")].copy()
    uncertain = full_labeled[full_labeled["candidate_category"].eq("uncertain")].copy()

    balanced_n = min(len(suspicious), len(real))
    suspicious_balanced = select_diverse_suspicious(suspicious, balanced_n)
    real_balanced = real.sort_values(
        ["rule_suspicious_score", "word_count"],
        ascending=[True, False],
    ).head(balanced_n)

    balanced = compact_training_frame(
        pd.concat([suspicious_balanced, real_balanced], ignore_index=True)
    ).sample(frac=1, random_state=42).reset_index(drop=True)
    extended = compact_training_frame(
        pd.concat([suspicious, real], ignore_index=True)
    ).sample(frac=1, random_state=42).reset_index(drop=True)
    uncertain_pool = compact_uncertain_frame(uncertain)

    balanced.to_csv(BALANCED_PATH, index=False)
    extended.to_csv(EXTENDED_PATH, index=False)
    uncertain_pool.to_csv(UNCERTAIN_PATH, index=False)
    write_data_dictionary()
    write_split_recommendation()
    write_handoff_summary(balanced, extended, uncertain_pool, full_labeled)

    print("HANDOFF DATASET SUMMARY")
    print(f"- balanced_1568 rows: {len(balanced)}, missing: {int(balanced.isna().sum().sum())}")
    print(f"- balanced labels: { {str(k): int(v) for k, v in balanced['final_label'].value_counts().to_dict().items()} }")
    print(f"- extended_2544 rows: {len(extended)}, missing: {int(extended.isna().sum().sum())}")
    print(f"- extended labels: { {str(k): int(v) for k, v in extended['final_label'].value_counts().to_dict().items()} }")
    print(f"- uncertain_pool rows: {len(uncertain_pool)}, missing: {int(uncertain_pool.isna().sum().sum())}")
    print("- Output:")
    print(f"  - {BALANCED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {EXTENDED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {UNCERTAIN_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {HANDOFF_SUMMARY_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
