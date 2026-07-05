"""Week 1 data audit and preprocessing for Digistar Usecase 12.

Scope:
- Audit available CSV files.
- Clean review text without changing the original text column.
- Standardize fake-review labels only when the label meaning is clear.
- Build early NLP and available behavioral/product/seller features.
- Save processed datasets and documentation.

No model training is done in this script.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "processed_data"
CLEAN_DIR = OUTPUT_DIR / "01_clean"
DOCS_DIR = OUTPUT_DIR / "docs"

DATASETS = {
    "train_review_only.csv": {
        "role": "dataset utama berlabel fake review",
        "output": "clean_train_review_only.csv",
        "expected_fake_label": True,
    },
    "review_shopee.csv": {
        "role": "dataset raw review Shopee dengan metadata",
        "output": "clean_review_shopee.csv",
        "expected_fake_label": False,
    },
    "dataset_panci_wajan.csv": {
        "role": "dataset konteks produk/seller",
        "output": "clean_dataset_panci_wajan.csv",
        "expected_fake_label": False,
    },
    "shopee_ulasan_label7.csv": {
        "role": "dataset tambahan corpus review bahasa Indonesia",
        "output": "clean_shopee_ulasan_label7.csv",
        "expected_fake_label": False,
    },
}

DOCUMENTATION_FILES = {
    "context.md": "file dokumentasi/konteks project",
}

TEXT_COLUMN_CANDIDATES = [
    "comment",
    "review",
    "reviews",
    "ulasan",
    "text",
    "content",
    "body",
]
LABEL_COLUMN_CANDIDATES = [
    "fakeornot",
    "fake_or_not",
    "is_fake",
    "fake",
    "label_fake",
    "label",
    "target",
    "class",
]
RATING_COLUMN_CANDIDATES = [
    "rating_star",
    "rating",
    "stars",
    "score",
]
TIME_COLUMN_CANDIDATES = [
    "ctime",
    "mtime",
    "tanggal",
    "date",
    "created_at",
    "timestamp",
]
USER_COLUMN_CANDIDATES = [
    "userid",
    "user_id",
    "reviewer_id",
    "author_id",
    "user",
    "author_username",
]
ITEM_COLUMN_CANDIDATES = [
    "item_id",
    "itemid",
    "product_id",
    "productid",
    "product",
]
SHOP_COLUMN_CANDIDATES = [
    "shop_id",
    "shopid",
    "seller_id",
    "sellerid",
    "author_shopid",
    "shop",
    "seller",
]
PRODUCT_TITLE_COLUMN_CANDIDATES = [
    "product_title",
    "product_name",
    "item_name",
    "name",
    "title",
]

FAKE_VALUES = {"fake", "fraud", "suspicious", "1", "true", "yes", "y"}
REAL_VALUES = {
    "original",
    "real",
    "not fake",
    "not_fake",
    "genuine",
    "0",
    "false",
    "no",
    "n",
}


def read_csv_robust(path: Path) -> pd.DataFrame | None:
    """Load CSV with a small encoding fallback."""
    if not path.exists():
        print(f"[SKIP] File tidak ditemukan: {path.name}")
        return None

    for encoding in ("utf-8", "utf-8-sig", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            print(f"[ERROR] Gagal membaca {path.name}: {exc}")
            return None

    print(f"[ERROR] Encoding tidak terbaca untuk {path.name}")
    return None


def normalize_col_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_first_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized_to_original = {normalize_col_name(col): col for col in df.columns}
    for candidate in candidates:
        normalized = normalize_col_name(candidate)
        if normalized in normalized_to_original:
            return normalized_to_original[normalized]
    return None


def find_all_columns(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    normalized_candidates = {normalize_col_name(candidate) for candidate in candidates}
    return [
        col
        for col in df.columns
        if normalize_col_name(col) in normalized_candidates
    ]


def clean_text(value: Any) -> str:
    """Clean review text while keeping repeated words intact."""
    if pd.isna(value):
        return ""

    text = html.unescape(str(value))
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)

    chars: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith(("L", "N")) or char.isspace():
            chars.append(char)
        elif char in "!?":
            chars.append(" ")
        else:
            chars.append(" ")

    text = "".join(chars)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: Any) -> list[str]:
    if pd.isna(text):
        return []
    return re.findall(r"\b\w+\b", str(text).lower())


def uppercase_ratio(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    letters = [char for char in str(value) if char.isalpha()]
    if not letters:
        return 0.0
    uppercase = sum(1 for char in letters if char.isupper())
    return uppercase / len(letters)


def repeated_word_count(tokens: list[str]) -> int:
    counts = Counter(tokens)
    return sum(count - 1 for count in counts.values() if count > 1)


def standardize_label(
    df: pd.DataFrame,
    file_name: str,
    expected_fake_label: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create label_fake only when values clearly mean fake/original."""
    info: dict[str, Any] = {
        "label_column": None,
        "label_available": False,
        "label_mapping": None,
        "label_note": "Tidak ada label fake/original yang jelas.",
        "label_unique_values": [],
    }

    label_col = find_first_column(df, LABEL_COLUMN_CANDIDATES)
    if label_col is None:
        return df, info

    unique_values = sorted(
        [str(value) for value in df[label_col].dropna().unique()],
        key=lambda item: item.lower(),
    )
    info.update(
        {
            "label_column": label_col,
            "label_available": True,
            "label_unique_values": unique_values,
        }
    )

    if not expected_fake_label:
        info["label_note"] = (
            f"Kolom {label_col} ditemukan, tetapi tidak dipakai sebagai label fake review."
        )
        return df, info

    normalized_values = {
        str(value).strip().lower()
        for value in df[label_col].dropna().unique()
    }
    if normalized_values and normalized_values.issubset(FAKE_VALUES | REAL_VALUES):
        mapping: dict[str, int] = {}
        for value in normalized_values:
            if value in FAKE_VALUES:
                mapping[value] = 1
            elif value in REAL_VALUES:
                mapping[value] = 0

        df["label_fake"] = (
            df[label_col]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(mapping)
            .astype("Int64")
        )
        info["label_mapping"] = mapping
        info["label_note"] = "label_fake dibuat: 0=original/real/not fake, 1=fake/suspicious."
    else:
        info["label_note"] = (
            f"Nilai label di {file_name} belum jelas. Unique value: {unique_values}"
        )

    return df, info


def add_text_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    original_text = df[text_col].fillna("")
    df["clean_review"] = original_text.map(clean_text)

    token_series = df["clean_review"].map(tokenize)
    df["char_count"] = df["clean_review"].str.len()
    df["word_count"] = token_series.map(len)
    df["unique_word_count"] = token_series.map(lambda words: len(set(words)))
    df["unique_word_ratio"] = np.where(
        df["word_count"] > 0,
        df["unique_word_count"] / df["word_count"],
        0.0,
    )
    df["repeated_word_count"] = token_series.map(repeated_word_count)
    df["repetition_score"] = np.where(
        df["word_count"] > 0,
        df["repeated_word_count"] / df["word_count"],
        0.0,
    )
    df["exclamation_count"] = original_text.map(lambda value: str(value).count("!"))
    df["uppercase_ratio"] = original_text.map(uppercase_ratio)
    return df


def choose_rating_column(df: pd.DataFrame) -> str | None:
    for candidate in RATING_COLUMN_CANDIDATES:
        col = find_first_column(df, [candidate])
        if col is not None and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def add_high_rating_short_review(df: pd.DataFrame, rating_col: str | None) -> pd.DataFrame:
    if rating_col is None or "word_count" not in df.columns:
        return df

    rating = pd.to_numeric(df[rating_col], errors="coerce")
    max_rating = rating.max(skipna=True)
    if pd.isna(max_rating):
        return df

    high_rating_threshold = 4 if max_rating <= 5 else 0.8 * max_rating
    df["high_rating_short_review"] = (
        (rating >= high_rating_threshold) & (df["word_count"] <= 3)
    ).astype(int)
    return df


def add_group_features(
    df: pd.DataFrame,
    group_col: str | None,
    rating_col: str | None,
    prefix: str,
) -> pd.DataFrame:
    if group_col is None:
        return df

    group = df.groupby(group_col, dropna=False)
    count_name = f"{prefix}_review_count"
    df[count_name] = group[group_col].transform("size")

    if rating_col is not None:
        rating = pd.to_numeric(df[rating_col], errors="coerce")
        temp_rating_col = f"__{prefix}_rating_numeric"
        df[temp_rating_col] = rating
        rating_group = df.groupby(group_col, dropna=False)[temp_rating_col]
        df[f"{prefix}_avg_rating"] = rating_group.transform("mean")
        if prefix == "user":
            df[f"{prefix}_rating_std"] = rating_group.transform("std").fillna(0.0)
        df.drop(columns=[temp_rating_col], inplace=True)

    if prefix == "seller" and "label_fake" in df.columns:
        label_numeric = pd.to_numeric(df["label_fake"], errors="coerce")
        temp_label_col = "__seller_label_fake_numeric"
        df[temp_label_col] = label_numeric
        df["seller_suspicious_ratio"] = (
            df.groupby(group_col, dropna=False)[temp_label_col].transform("mean")
        )
        df.drop(columns=[temp_label_col], inplace=True)

    return df


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "head": df.head(5),
        "missing": {col: int(value) for col, value in df.isna().sum().items()},
        "duplicate_count": int(df.duplicated().sum()),
        "text_columns": find_all_columns(df, TEXT_COLUMN_CANDIDATES),
        "label_columns": find_all_columns(df, LABEL_COLUMN_CANDIDATES),
        "rating_columns": find_all_columns(df, RATING_COLUMN_CANDIDATES),
        "time_columns": find_all_columns(df, TIME_COLUMN_CANDIDATES),
        "user_columns": find_all_columns(df, USER_COLUMN_CANDIDATES),
        "item_columns": find_all_columns(df, ITEM_COLUMN_CANDIDATES),
        "shop_columns": find_all_columns(df, SHOP_COLUMN_CANDIDATES),
        "product_title_columns": find_all_columns(df, PRODUCT_TITLE_COLUMN_CANDIDATES),
    }


def print_audit(file_name: str, audit: dict[str, Any]) -> None:
    print("\n" + "=" * 90)
    print(f"DATA AUDIT: {file_name}")
    print("=" * 90)
    print(f"Jumlah baris x kolom: {audit['rows']} x {audit['columns']}")
    print("Nama kolom:")
    print(audit["column_names"])
    print("\nTipe data:")
    for col, dtype in audit["dtypes"].items():
        print(f"- {col}: {dtype}")
    print("\n5 baris pertama:")
    print(audit["head"].to_string())
    print("\nMissing value per kolom:")
    for col, count in audit["missing"].items():
        print(f"- {col}: {count}")
    print(f"\nJumlah duplikat: {audit['duplicate_count']}")
    print("\nKolom penting yang terdeteksi:")
    print(f"- teks review/comment: {audit['text_columns']}")
    print(f"- label: {audit['label_columns']}")
    print(f"- rating: {audit['rating_columns']}")
    print(f"- tanggal/waktu: {audit['time_columns']}")
    print(f"- user/reviewer id: {audit['user_columns']}")
    print(f"- item/product id: {audit['item_columns']}")
    print(f"- shop/seller id: {audit['shop_columns']}")
    print(f"- nama produk/product title: {audit['product_title_columns']}")


def process_dataset(file_name: str, config: dict[str, Any]) -> dict[str, Any] | None:
    path = PROJECT_ROOT / file_name
    df = read_csv_robust(path)
    if df is None:
        return None

    audit_before = audit_dataset(df)
    print_audit(file_name, audit_before)

    # Basic dataset fix: empty rows and exact duplicates do not help modeling.
    rows_before = len(df)
    df = df.dropna(how="all").copy()
    empty_rows_removed = rows_before - len(df)
    duplicate_rows_before_cleaning = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    duplicate_rows_removed = duplicate_rows_before_cleaning

    df, label_info = standardize_label(
        df=df,
        file_name=file_name,
        expected_fake_label=bool(config["expected_fake_label"]),
    )

    text_col = find_first_column(df, TEXT_COLUMN_CANDIDATES)
    rating_col = choose_rating_column(df)
    user_col = find_first_column(df, USER_COLUMN_CANDIDATES)
    shop_col = find_first_column(df, SHOP_COLUMN_CANDIDATES)
    item_col = find_first_column(df, ITEM_COLUMN_CANDIDATES)

    features_created: list[str] = []
    if text_col is not None:
        df = add_text_features(df, text_col)
        features_created.extend(
            [
                "clean_review",
                "char_count",
                "word_count",
                "unique_word_count",
                "unique_word_ratio",
                "repeated_word_count",
                "repetition_score",
                "exclamation_count",
                "uppercase_ratio",
            ]
        )
        df = add_high_rating_short_review(df, rating_col)
        if "high_rating_short_review" in df.columns:
            features_created.append("high_rating_short_review")

    # Review-count aggregates are only valid for datasets where each row is a review.
    if text_col is not None:
        df = add_group_features(df, user_col, rating_col, "user")
        for col in ["user_review_count", "user_avg_rating", "user_rating_std"]:
            if col in df.columns:
                features_created.append(col)

        df = add_group_features(df, shop_col, rating_col, "seller")
        for col in ["seller_review_count", "seller_avg_rating", "seller_suspicious_ratio"]:
            if col in df.columns:
                features_created.append(col)

        df = add_group_features(df, item_col, rating_col, "product")
        for col in ["product_review_count", "product_avg_rating"]:
            if col in df.columns:
                features_created.append(col)

    output_path = CLEAN_DIR / str(config["output"])
    df.to_csv(output_path, index=False)

    audit_after = audit_dataset(df)
    return {
        "file_name": file_name,
        "role": config["role"],
        "source_path": path,
        "output_path": output_path,
        "audit_before": audit_before,
        "audit_after": audit_after,
        "label_info": label_info,
        "text_col": text_col,
        "rating_col": rating_col,
        "user_col": user_col,
        "shop_col": shop_col,
        "item_col": item_col,
        "product_title_col": find_first_column(df, PRODUCT_TITLE_COLUMN_CANDIDATES),
        "empty_rows_removed": int(empty_rows_removed),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "features_created": sorted(set(features_created)),
    }


def md_list(values: list[Any]) -> str:
    if not values:
        return "-"
    return ", ".join(f"`{value}`" for value in values)


def missing_summary(missing: dict[str, int]) -> str:
    non_zero = {col: count for col, count in missing.items() if count > 0}
    if not non_zero:
        return "Tidak ada missing value."
    return ", ".join(f"`{col}`={count}" for col, count in non_zero.items())


def can_model_statement(result: dict[str, Any]) -> str:
    file_name = result["file_name"]
    if file_name == "train_review_only.csv" and "label_fake" in result["audit_after"]["column_names"]:
        return "Dapat dipakai sebagai dataset utama modeling fake review."
    if result["text_col"] is not None:
        return "Dapat dipakai sebagai data pendukung/corpus teks. Tidak menjadi label fake review utama."
    return "Dipakai sebagai data pendukung konteks produk/seller, bukan dataset label fake review."


def write_data_summary(results: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Data Summary - Digistar Usecase 12",
        "",
        "Scope minggu 1: audit data, fix data dasar, dan preprocessing. Tidak ada model final di tahap ini.",
        "",
        "## Ringkasan Perbandingan Dataset",
        "",
        "| Dataset | Peran | Baris x Kolom Sumber | Baris x Kolom Bersih | Teks | Label | Rating | User | Shop/Seller | Item/Product | Duplikat Sumber |",
        "|---|---|---:|---:|---|---|---|---|---|---|---:|",
    ]

    for result in results:
        before = result["audit_before"]
        after = result["audit_after"]
        lines.append(
            "| {dataset} | {role} | {rows_before} x {cols_before} | {rows_after} x {cols_after} | {text} | {label} | {rating} | {user} | {shop} | {item} | {dup} |".format(
                dataset=result["file_name"],
                role=result["role"],
                rows_before=before["rows"],
                cols_before=before["columns"],
                rows_after=after["rows"],
                cols_after=after["columns"],
                text=result["text_col"] or "-",
                label=result["label_info"]["label_column"] or "-",
                rating=result["rating_col"] or "-",
                user=result["user_col"] or "-",
                shop=result["shop_col"] or "-",
                item=result["item_col"] or "-",
                dup=before["duplicate_count"],
            )
        )

    lines.extend(["", "## Detail Dataset", ""])

    for result in results:
        before = result["audit_before"]
        label_info = result["label_info"]
        lines.extend(
            [
                f"### {result['file_name']}",
                "",
                f"- Peran dataset: {result['role']}",
                f"- Ukuran sumber: {before['rows']} baris, {before['columns']} kolom",
                f"- Ukuran bersih: {result['audit_after']['rows']} baris, {result['audit_after']['columns']} kolom",
                f"- Kolom teks review/comment: {md_list(before['text_columns'])}",
                f"- Kolom label: {md_list(before['label_columns'])}",
                f"- Kolom rating: {md_list(before['rating_columns'])}",
                f"- Kolom waktu: {md_list(before['time_columns'])}",
                f"- Kolom user/reviewer: {md_list(before['user_columns'])}",
                f"- Kolom shop/seller: {md_list(before['shop_columns'])}",
                f"- Kolom item/product: {md_list(before['item_columns'])}",
                f"- Kolom nama produk: {md_list(before['product_title_columns'])}",
                f"- Ketersediaan label: {label_info['label_note']}",
                f"- Unique value label: {label_info['label_unique_values'] or '-'}",
                f"- Missing value sumber: {missing_summary(before['missing'])}",
                f"- Duplikat sumber: {before['duplicate_count']}",
                f"- Baris kosong penuh yang dibuang: {result['empty_rows_removed']}",
                f"- Duplikat persis yang dibuang: {result['duplicate_rows_removed']}",
                f"- Status penggunaan: {can_model_statement(result)}",
                "",
            ]
        )

    for doc_name, role in DOCUMENTATION_FILES.items():
        doc_path = PROJECT_ROOT / doc_name
        lines.extend(
            [
                f"### {doc_name}",
                "",
                f"- Peran file: {role}",
                f"- Status: {'ditemukan' if doc_path.exists() else 'tidak ditemukan'}",
                "",
            ]
        )

    (DOCS_DIR / "data_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_preprocessing_notes(results: list[dict[str, Any]]) -> None:
    main_result = next(
        (result for result in results if result["file_name"] == "train_review_only.csv"),
        None,
    )
    mapping_text = "-"
    if main_result and main_result["label_info"]["label_mapping"]:
        mapping = main_result["label_info"]["label_mapping"]
        mapping_text = ", ".join(f"`{key}` -> {value}" for key, value in mapping.items())

    feature_lines: list[str] = []
    for result in results:
        feature_lines.append(
            f"- {result['file_name']}: {md_list(result['features_created'])}"
        )

    lines = [
        "# Preprocessing Notes - Digistar Usecase 12",
        "",
        "Tahap ini hanya menyiapkan data untuk modeling berikutnya. Script tidak melatih model final dan tidak membuat skor final.",
        "",
        "## Langkah Preprocessing",
        "",
        "1. CSV dibaca dengan pandas. Jika file tidak ada, proses dataset itu dilewati tanpa menghentikan seluruh script.",
        "2. Audit dilakukan sebelum cleaning: ukuran data, nama kolom, tipe data, 5 baris pertama, missing value, duplikat, dan kolom kunci.",
        "3. Baris kosong penuh dibuang. Duplikat persis juga dibuang supaya data bersih tidak dipenuhi salinan baris yang sama.",
        "4. Kolom review asli dipertahankan. Kolom baru `clean_review` dibuat dari teks yang sudah lowercase, tanpa URL, tanpa HTML tag, tanpa emoji/simbol non-teks, tanpa tanda baca berlebihan, dan spasi sudah dirapikan.",
        "5. Kata repetitif tidak dihapus. Repetisi justru dihitung karena bisa berguna untuk mendeteksi pola review mencurigakan.",
        "6. Fitur awal dibuat hanya dari kolom yang benar-benar ada di dataset.",
        "",
        "## Mapping Label",
        "",
        f"- Dataset utama: `train_review_only.csv`",
        f"- Kolom label asli: `{main_result['label_info']['label_column'] if main_result else '-'}`",
        f"- Mapping yang dipakai: {mapping_text}",
        "- Kolom baru: `label_fake`, dengan 0=original/real/not fake dan 1=fake/suspicious.",
        "- `shopee_ulasan_label7.csv` punya kolom `label` bernilai sentimen (`positif`/`negatif`). Kolom itu tidak dipakai sebagai label fake review.",
        "",
        "## Fitur yang Dibuat",
        "",
        "- Fitur teks: `char_count`, `word_count`, `unique_word_count`, `unique_word_ratio`, `repeated_word_count`, `repetition_score`, `exclamation_count`, `uppercase_ratio`.",
        "- Fitur rating-teks: `high_rating_short_review` bernilai 1 jika rating minimal 4 dari skala 1-5 dan jumlah kata maksimal 3. Alasannya: review bintang tinggi yang terlalu pendek sering perlu dicek lagi dalam kasus fake review, walau fitur ini bukan bukti final.",
        "- Fitur user jika kolom user tersedia: `user_review_count`, `user_avg_rating`, `user_rating_std`.",
        "- Fitur seller jika kolom shop/seller tersedia: `seller_review_count`, `seller_avg_rating`, `seller_suspicious_ratio` jika `label_fake` tersedia.",
        "- Fitur produk jika kolom item/product tersedia: `product_review_count`, `product_avg_rating`.",
        "",
        "Rincian per dataset:",
        "",
        *feature_lines,
        "",
        "## Keterbatasan Dataset",
        "",
        "- Dataset publik ini tidak punya IP address, device fingerprint, pola login, verified transaction asli, relasi buyer-seller, riwayat transaksi, atau bukti transaksi fiktif.",
        "- Karena kolom itu tidak tersedia, script tidak membuat fitur palsu untuk meniru data internal Shopee.",
        "- `AI Trust Score` belum dihitung di minggu 1. Tahap ini hanya menyiapkan fitur awal yang nantinya bisa dipakai untuk scoring/modeling.",
        "- `review_shopee.csv` berisi banyak baris kosong. Baris itu dibuang dari file bersih.",
        "- `dataset_panci_wajan.csv` tidak punya teks review. Data ini lebih cocok untuk konteks produk/seller, misalnya harga, rating produk, stok, view, lokasi toko, dan status seller.",
        "- `shopee_ulasan_label7.csv` berisi ulasan aplikasi Shopee dan label sentimen. Pakai sebagai corpus tambahan Bahasa Indonesia, bukan label fake/original.",
        "",
        "## Fitur Ideal B2B yang Tidak Tersedia",
        "",
        "Konsep Gembok Ganda tetap jadi arah solusi: NLP Core plus konteks behavioral/seller/product. Untuk dataset minggu 1, sisi NLP dan sebagian konteks produk/seller bisa disiapkan. Data internal seperti IP address, pola login, verified transaction asli, device fingerprint, histori transaksi, serta relasi buyer-seller tidak tersedia, jadi tidak digunakan.",
    ]

    (DOCS_DIR / "preprocessing_notes.md").write_text("\n".join(lines), encoding="utf-8")


def print_final_summary(results: list[dict[str, Any]]) -> None:
    processed_files = [result["file_name"] for result in results]
    saved_files = [str(result["output_path"].relative_to(PROJECT_ROOT)) for result in results]
    main_dataset = [
        result["file_name"]
        for result in results
        if result["file_name"] == "train_review_only.csv"
        and "label_fake" in result["audit_after"]["column_names"]
    ]
    supporting = [
        result["file_name"]
        for result in results
        if result["file_name"] not in main_dataset
    ]

    print("\n" + "=" * 90)
    print("RINGKASAN AKHIR")
    print("=" * 90)
    print("File yang berhasil diproses:")
    for file_name in processed_files:
        print(f"- {file_name}")

    print("\nFile bersih yang berhasil disimpan:")
    for file_name in saved_files:
        print(f"- {file_name}")
    print("- processed_data/docs/data_summary.md")
    print("- processed_data/docs/preprocessing_notes.md")

    print("\nDataset utama fake review:")
    print(f"- {main_dataset[0] if main_dataset else 'Belum ada dataset utama berlabel jelas.'}")

    print("\nDataset pendukung:")
    for file_name in supporting:
        print(f"- {file_name}")

    print("\nKeterbatasan data yang ditemukan:")
    print("- Tidak ada IP address, pola login, verified transaction asli, atau relasi buyer-seller.")
    print("- shopee_ulasan_label7.csv berlabel sentimen, bukan fake/original.")
    print("- dataset_panci_wajan.csv berisi konteks produk/seller, bukan teks review.")
    print("- Tahap ini tidak melatih model final.")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    CLEAN_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    results: list[dict[str, Any]] = []
    for file_name, config in DATASETS.items():
        result = process_dataset(file_name, config)
        if result is not None:
            results.append(result)

    if results:
        write_data_summary(results)
        write_preprocessing_notes(results)

    print_final_summary(results)


if __name__ == "__main__":
    main()
