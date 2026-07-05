"""Create the main handoff dataset without empty review text.

Input:
- processed_data/06_handoff/balanced_1568.csv

Output:
- processed_data/06_handoff/balanced_1328_no_empty_text.csv
- processed_data/06_handoff/balanced_1328_no_empty_text_summary.md

No model training is done here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
HANDOFF_DIR = PROJECT_ROOT / "processed_data" / "06_handoff"

PRIMARY_INPUT_PATH = HANDOFF_DIR / "balanced_1568.csv"
LEGACY_INPUT_PATH = HANDOFF_DIR / "balanced_1568_modeling_ready.csv"
OUTPUT_PATH = HANDOFF_DIR / "balanced_1328_no_empty_text.csv"
SUMMARY_PATH = HANDOFF_DIR / "balanced_1328_no_empty_text_summary.md"


def read_input() -> pd.DataFrame:
    if PRIMARY_INPUT_PATH.exists():
        return pd.read_csv(PRIMARY_INPUT_PATH)
    if LEGACY_INPUT_PATH.exists():
        return pd.read_csv(LEGACY_INPUT_PATH)
    raise FileNotFoundError(
        "File input tidak ditemukan. Jalankan 07_create_handoff_datasets.py dulu. "
        f"Expected: {PRIMARY_INPUT_PATH} atau {LEGACY_INPUT_PATH}"
    )


def make_stratified_split(df: pd.DataFrame) -> pd.Series:
    split = pd.Series(index=df.index, dtype="object")
    for _, group in df.groupby("final_label"):
        shuffled = group.sample(frac=1, random_state=1328)
        n = len(shuffled)
        train_end = int(n * 0.70)
        valid_end = int(n * 0.85)
        split.loc[shuffled.index[:train_end]] = "train"
        split.loc[shuffled.index[train_end:valid_end]] = "valid"
        split.loc[shuffled.index[valid_end:]] = "test"
    return split


def create_no_empty_balanced(df: pd.DataFrame) -> pd.DataFrame:
    if "is_empty_review" not in df.columns:
        df = df.copy()
        df["is_empty_review"] = (
            df.get("clean_review", "")
            .fillna("")
            .astype(str)
            .str.strip()
            .isin(["", "[NO_REVIEW_TEXT]"])
            .astype(int)
        )

    non_empty = df[df["is_empty_review"].astype(int).eq(0)].copy()
    suspicious = non_empty[non_empty["final_label"].astype(int).eq(1)].copy()
    real = non_empty[non_empty["final_label"].astype(int).eq(0)].copy()
    n = min(len(suspicious), len(real))

    suspicious = suspicious.sample(n=n, random_state=1328)
    real = real.sample(n=n, random_state=1328)
    output = pd.concat([suspicious, real], ignore_index=True)
    output = output.sample(frac=1, random_state=2026).reset_index(drop=True)

    output["row_id"] = [f"BR1328-{idx:04d}" for idx in range(1, len(output) + 1)]
    output["split_hint"] = make_stratified_split(output)
    output["text_for_model"] = output["clean_review"].astype(str)
    output["is_empty_review"] = 0
    return output


def table_text(table: pd.DataFrame) -> str:
    table = table.reset_index()
    headers = [str(col) for col in table.columns]
    rows = [[str(value) for value in row] for row in table.to_numpy().tolist()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_summary(df: pd.DataFrame) -> None:
    split_counts = df.groupby(["split_hint", "final_label"]).size().unstack(fill_value=0)
    lines = [
        "# Balanced 1328 No Empty Text Summary",
        "",
        "File ini adalah versi utama yang direkomendasikan untuk baseline NLP karena semua baris punya teks review.",
        "",
        "## Output",
        "",
        "- `processed_data/06_handoff/balanced_1328_no_empty_text.csv`",
        "",
        "## Ringkasan",
        "",
        f"- Total baris: {len(df)}",
        f"- Total kolom: {df.shape[1]}",
        f"- Missing value: {int(df.isna().sum().sum())}",
        f"- Distribusi label: { {str(k): int(v) for k, v in df['final_label'].value_counts().to_dict().items()} }",
        f"- Review kosong: {int(df['is_empty_review'].sum())}",
        "",
        "## Split Hint",
        "",
        table_text(split_counts),
        "",
        "## Catatan",
        "",
        "- File ini membuang 120 review kosong dari versi `balanced_1568_modeling_ready.csv`.",
        "- Ukuran maksimal balanced tanpa review kosong menjadi 1.328 baris: 664 real dan 664 suspicious.",
        "- Gunakan file ini untuk baseline NLP utama.",
        "- Jika engineer ingin eksperimen hybrid metadata, versi dengan review kosong masih tersedia di `balanced_1568_modeling_ready.csv`.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    source = read_input()
    output = create_no_empty_balanced(source)
    output.to_csv(OUTPUT_PATH, index=False)
    write_summary(output)

    print("NO EMPTY TEXT HANDOFF SUMMARY")
    print(f"- output: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"- rows: {len(output)}")
    print(f"- columns: {output.shape[1]}")
    print(f"- missing cells: {int(output.isna().sum().sum())}")
    print(f"- labels: { {str(k): int(v) for k, v in output['final_label'].value_counts().to_dict().items()} }")
    print(f"- empty reviews: {int(output['is_empty_review'].sum())}")
    print(f"- summary: {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
