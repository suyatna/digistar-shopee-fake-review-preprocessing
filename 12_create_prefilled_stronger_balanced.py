"""Create a stronger prefilled balanced dataset from uncertain_pool.

This creates a rule-prefilled balanced addition:
- 445 suspicious/fake-like
- 445 real/original

Then merges it with balanced_1328_no_empty_text.csv:
- final output: 2,218 rows, balanced 1,109 / 1,109

No model training is done here.
"""

from __future__ import annotations

from pathlib import Path
import importlib.util
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
HANDOFF_DIR = PROJECT_ROOT / "processed_data" / "06_handoff"
CLEAN_DIR = PROJECT_ROOT / "processed_data" / "01_clean"

BASE_PATH = HANDOFF_DIR / "balanced_1328_no_empty_text.csv"
REVIEW_PATH = CLEAN_DIR / "clean_review_shopee.csv"
RULE_SCRIPT_PATH = PROJECT_ROOT / "02_rule_based_labeling.py"

PREFILLED_PATH = HANDOFF_DIR / "uncertain_prefilled_balanced_890.csv"
STRONGER_PATH = HANDOFF_DIR / "stronger_prefilled_balanced_2218.csv"
SUMMARY_PATH = HANDOFF_DIR / "stronger_prefilled_balanced_2218_summary.md"

MODEL_COLUMNS = [
    "row_id",
    "final_label",
    "label_name",
    "text_for_model",
    "split_hint",
    "group_split_hint_user",
    "label_quality",
    "candidate_category",
    "clean_review",
    "comment",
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

NUMERIC_ZERO = [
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
]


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


def add_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for col in NUMERIC_ZERO:
        if col not in data.columns:
            data[col] = 0
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)
    if "text_for_model" not in data.columns:
        data["text_for_model"] = data["clean_review"].fillna("").astype(str)
    data["text_for_model"] = data["text_for_model"].fillna("").astype(str)
    data = data[data["text_for_model"].str.strip().ne("")]
    data = data[data["text_for_model"].ne("[NO_REVIEW_TEXT]")]
    data["is_empty_review"] = 0
    return data


def make_label_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    score = pd.to_numeric(df["rule_suspicious_score"], errors="coerce").fillna(0)
    rep = pd.to_numeric(df["repetition_score"], errors="coerce").fillna(0)
    uniq = pd.to_numeric(df["unique_word_ratio"], errors="coerce").fillna(0)
    wc = pd.to_numeric(df["word_count"], errors="coerce").fillna(0)
    rating = pd.to_numeric(df["rating_star"], errors="coerce").fillna(0)
    reasons = df["rule_reasons"].fillna("").astype(str).str.lower()

    suspicious = (
        (score >= 2.7)
        | ((rating >= 5) & (wc <= 6) & (score >= 2.0))
        | ((rep >= 0.15) & (score >= 2.0))
        | (reasons.str.contains("teks review sama|seragam") & (score >= 2.0))
    )
    real = (
        ((score <= 1.2) & (wc >= 9) & (rep <= 0.12) & (uniq >= 0.70))
        | ((rating <= 2) & (wc >= 8) & (score <= 2.0))
    )
    real = real & ~suspicious
    return suspicious, real


def select_diverse(df: pd.DataFrame, n: int, label: int) -> pd.DataFrame:
    data = df.copy()
    data["_text_key"] = data["clean_review"].fillna("").astype(str).str.strip().str.lower()
    data["_text_rank"] = data.groupby("_text_key").cumcount()
    data = data[data["_text_rank"] < 3].copy()
    if len(data) < n:
        data = df.copy()
    data = data.head(n).copy()
    data["final_label"] = label
    data["label_name"] = "suspicious_fake_like" if label == 1 else "real_original"
    data["label_quality"] = "prefilled_rule_from_uncertain_pool"
    data["candidate_category"] = "prefilled_suspicious_from_uncertain" if label == 1 else "prefilled_real_from_uncertain"
    data["split_hint"] = "needs_resplit"
    data["group_split_hint_user"] = "needs_resplit"
    data = data.drop(columns=[col for col in data.columns if col.startswith("_")], errors="ignore")
    return data


def make_stratified_split(df: pd.DataFrame) -> pd.Series:
    split = pd.Series(index=df.index, dtype="object")
    for _, group in df.groupby("final_label"):
        shuffled = group.sample(frac=1, random_state=2218)
        n = len(shuffled)
        train_end = int(n * 0.70)
        valid_end = int(n * 0.85)
        split.loc[shuffled.index[:train_end]] = "train"
        split.loc[shuffled.index[train_end:valid_end]] = "valid"
        split.loc[shuffled.index[valid_end:]] = "test"
    return split


def make_group_split_user(df: pd.DataFrame) -> pd.Series:
    user_key = pd.to_numeric(df["userid"], errors="coerce").fillna(-1).astype("int64")
    bucket = user_key.mod(100)
    split = pd.Series("train", index=df.index, dtype="object")
    split.loc[(bucket >= 70) & (bucket < 85)] = "valid"
    split.loc[bucket >= 85] = "test"
    return split


def align_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = add_missing_features(df)
    for col in MODEL_COLUMNS:
        if col not in data.columns:
            data[col] = "[MISSING]"
    data = data[MODEL_COLUMNS].copy()
    data = data.fillna("[MISSING]")
    return data


def write_summary(prefilled: pd.DataFrame, stronger: pd.DataFrame, suspicious_count: int, real_count: int) -> None:
    split_counts = stronger.groupby(["split_hint", "final_label"]).size().unstack(fill_value=0)
    lines = [
        "# Stronger Prefilled Balanced 2218 Summary",
        "",
        "File ini dibuat untuk memperkuat dataset dengan label prefilled dari `uncertain_pool.csv`.",
        "",
        "## Output",
        "",
        "- `processed_data/06_handoff/uncertain_prefilled_balanced_890.csv`",
        "- `processed_data/06_handoff/stronger_prefilled_balanced_2218.csv`",
        "",
        "## Ringkasan",
        "",
        f"- Kandidat suspicious yang memenuhi rule: {suspicious_count}",
        f"- Kandidat real yang memenuhi rule: {real_count}",
        f"- Tambahan dipakai: {len(prefilled)} baris",
        f"- Dataset final: {len(stronger)} baris",
        f"- Missing value: {int(stronger.isna().sum().sum())}",
        f"- Distribusi label: { {str(k): int(v) for k, v in stronger['final_label'].value_counts().to_dict().items()} }",
        "",
        "## Split Hint",
        "",
        split_counts.reset_index().to_string(index=False),
        "",
        "## Catatan",
        "",
        "- Ini masih prefilled rule, bukan validasi manusia.",
        "- File ini lebih kuat untuk baseline eksperimen karena jumlah data naik dari 1.328 ke 2.218 dan tetap balanced.",
        "- Kalau butuh dataset paling bersih, tetap pakai `balanced_1328_no_empty_text.csv`.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    base = read_csv_required(BASE_PATH)
    review_df = read_csv_required(REVIEW_PATH)
    rule_module = load_rule_module()
    thresholds = rule_module.build_thresholds(review_df)
    full_labeled = rule_module.score_reviews(review_df, thresholds)
    uncertain = full_labeled[full_labeled["candidate_category"].eq("uncertain")].copy()
    uncertain = add_missing_features(uncertain)

    suspicious_mask, real_mask = make_label_masks(uncertain)
    suspicious_pool = uncertain[suspicious_mask].sort_values(
        ["rule_suspicious_score", "repetition_score", "word_count"],
        ascending=[False, False, True],
    )
    real_pool = uncertain[real_mask].sort_values(
        ["rule_suspicious_score", "word_count"],
        ascending=[True, False],
    )

    n = min(len(suspicious_pool), len(real_pool))
    suspicious = select_diverse(suspicious_pool, n, 1)
    real = select_diverse(real_pool, n, 0)
    prefilled = pd.concat([suspicious, real], ignore_index=True).sample(frac=1, random_state=2026).reset_index(drop=True)
    prefilled["row_id"] = [f"UP0890-{idx:04d}" for idx in range(1, len(prefilled) + 1)]
    prefilled = align_model_columns(prefilled)

    base = align_model_columns(base)
    stronger = pd.concat([base, prefilled], ignore_index=True).sample(frac=1, random_state=2218).reset_index(drop=True)
    stronger["row_id"] = [f"SB2218-{idx:04d}" for idx in range(1, len(stronger) + 1)]
    stronger["split_hint"] = make_stratified_split(stronger)
    stronger["group_split_hint_user"] = make_group_split_user(stronger)
    stronger = stronger.fillna("[MISSING]")

    prefilled.to_csv(PREFILLED_PATH, index=False)
    stronger.to_csv(STRONGER_PATH, index=False)
    write_summary(prefilled, stronger, len(suspicious_pool), len(real_pool))

    print("STRONGER PREFILLED BALANCED SUMMARY")
    print(f"- suspicious candidates available: {len(suspicious_pool)}")
    print(f"- real candidates available: {len(real_pool)}")
    print(f"- prefilled rows: {len(prefilled)}")
    print(f"- stronger rows: {len(stronger)}")
    print(f"- missing cells: {int(stronger.isna().sum().sum())}")
    print(f"- labels: { {str(k): int(v) for k, v in stronger['final_label'].value_counts().to_dict().items()} }")
    print("- Output:")
    print(f"  - {PREFILLED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {STRONGER_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  - {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
