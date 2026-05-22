import os
from pathlib import Path
from datetime import datetime
import pandas as pd

BASE_DIR = Path(r"C:\Users\82108\Desktop\battlefi_local_sim")
OUT_DIR = BASE_DIR / "local_csv_txt_review_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_TXT = OUT_DIR / "battlefi_local_all_csv_review.txt"

KEYWORDS = [
    "battlefi", "battlefield", "tactical", "airsim",
    "softmax", "edl", "scan", "summary", "comparison",
    "prediction", "predictions", "bias", "calibration",
    "valtuned", "val_tuned", "distill", "dino", "llm",
    "manifest", "label", "annotation", "object"
]

EXCLUDE_DIRS = [
    ".git", "__pycache__", ".ipynb_checkpoints",
    ".venv", "venv", "env", "site-packages",
    "node_modules", ".cache"
]

def is_excluded(path: Path):
    p = str(path).lower()
    return any(x.lower() in p for x in EXCLUDE_DIRS)

def is_relevant_csv(path: Path):
    p = str(path).lower()
    return path.suffix.lower() == ".csv" and any(k in p for k in KEYWORDS)

def read_csv_safe(path: Path):
    encodings = ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return None

def write_section(f, title):
    f.write("\n" + "=" * 120 + "\n")
    f.write(title + "\n")
    f.write("=" * 120 + "\n")

csv_files = []
for root, dirs, files in os.walk(BASE_DIR):
    root_path = Path(root)
    dirs[:] = [d for d in dirs if not is_excluded(root_path / d)]
    if is_excluded(root_path):
        continue

    for name in files:
        path = root_path / name
        if path.suffix.lower() == ".csv":
            csv_files.append(path)

csv_files = sorted(csv_files, key=lambda p: str(p).lower())
relevant_csv_files = [p for p in csv_files if is_relevant_csv(p)]

with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write("Battlefi Local CSV Full TXT Review\n")
    f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"BASE_DIR: {BASE_DIR}\n")
    f.write(f"Total CSV found: {len(csv_files)}\n")
    f.write(f"Relevant CSV found: {len(relevant_csv_files)}\n")

    write_section(f, "1. All CSV Path List")
    for i, p in enumerate(csv_files, 1):
        try:
            size_mb = p.stat().st_size / (1024 * 1024)
            mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            size_mb = -1
            mtime = ""
        f.write(f"[{i}] {p}\n")
        f.write(f"    size_mb={size_mb:.4f}, modified={mtime}\n")

    write_section(f, "2. Relevant CSV Path List")
    for i, p in enumerate(relevant_csv_files, 1):
        f.write(f"[{i}] {p}\n")

    write_section(f, "3. CSV Detailed Preview and Summary")

    for idx, path in enumerate(relevant_csv_files, 1):
        write_section(f, f"CSV {idx}/{len(relevant_csv_files)}: {path.name}")
        f.write(f"PATH: {path}\n")

        try:
            size_mb = path.stat().st_size / (1024 * 1024)
            mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"SIZE_MB: {size_mb:.4f}\n")
            f.write(f"MODIFIED: {mtime}\n")
        except Exception:
            pass

        df = read_csv_safe(path)

        if df is None:
            f.write("[READ FAILED]\n")
            continue

        f.write(f"SHAPE: {df.shape}\n\n")

        f.write("[COLUMNS]\n")
        for c in df.columns:
            f.write(f"- {c}\n")

        f.write("\n[HEAD 20]\n")
        with pd.option_context(
            "display.max_rows", 30,
            "display.max_columns", 120,
            "display.width", 260,
            "display.max_colwidth", 160,
        ):
            f.write(df.head(20).to_string(index=False))
            f.write("\n")

        # categorical summaries
        interesting_cat_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in [
                "tactical_state", "report_control", "evidence_level",
                "risk_level", "calibration_status", "head_type",
                "model", "field", "value", "input_mode", "same_",
                "bias", "confirmed"
            ])
        ]

        if interesting_cat_cols:
            f.write("\n[VALUE COUNTS: IMPORTANT CATEGORICAL COLUMNS]\n")
            for c in interesting_cat_cols[:40]:
                f.write(f"\n--- {c} ---\n")
                try:
                    vc = df[c].value_counts(dropna=False).head(30)
                    f.write(vc.to_string())
                    f.write("\n")
                except Exception as e:
                    f.write(f"[VALUE COUNT FAILED] {e}\n")

        # numeric summaries
        interesting_num_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in [
                "confidence", "uncertainty", "margin",
                "strength", "ece", "spearman",
                "accuracy", "macro_f1", "count", "ratio",
                "score", "loss"
            ])
        ]

        if interesting_num_cols:
            f.write("\n[DESCRIBE: IMPORTANT NUMERIC COLUMNS]\n")
            for c in interesting_num_cols[:60]:
                try:
                    s = pd.to_numeric(df[c], errors="coerce")
                    if s.notna().sum() == 0:
                        continue
                    f.write(f"\n--- {c} ---\n")
                    f.write(s.describe().to_string())
                    f.write("\n")
                except Exception as e:
                    f.write(f"[DESCRIBE FAILED] {c}: {e}\n")

        # special frame-comparison metrics
        needed = {
            "softmax_tactical_state",
            "edl_tactical_state",
            "softmax_report_control",
            "edl_report_control",
        }
        if needed.issubset(set(df.columns)):
            f.write("\n[SPECIAL BIAS AUDIT METRICS]\n")
            n = len(df)
            soft_confirmed = df["softmax_tactical_state"].eq("confirmed_enemy_contact")
            edl_confirmed = df["edl_tactical_state"].eq("confirmed_enemy_contact")
            soft_withhold = df["softmax_report_control"].eq("withhold_decision")
            edl_recon = df["edl_report_control"].eq("request_additional_recon")
            edl_report_confirmed = df["edl_report_control"].eq("report_confirmed")

            metrics = {
                "N": n,
                "soft_confirmed_count": int(soft_confirmed.sum()),
                "soft_confirmed_ratio": float(soft_confirmed.mean()),
                "edl_confirmed_count": int(edl_confirmed.sum()),
                "edl_confirmed_ratio": float(edl_confirmed.mean()),
                "soft_withhold_count": int(soft_withhold.sum()),
                "soft_withhold_ratio": float(soft_withhold.mean()),
                "edl_recon_count": int(edl_recon.sum()),
                "edl_recon_ratio": float(edl_recon.mean()),
                "edl_report_confirmed_count": int(edl_report_confirmed.sum()),
                "edl_report_confirmed_ratio": float(edl_report_confirmed.mean()),
            }

            if "softmax_confirmed_to_edl_recon_or_withhold" in df.columns:
                flag = df["softmax_confirmed_to_edl_recon_or_withhold"].astype(bool)
                metrics["softmax_confirmed_to_edl_recon_or_withhold_count"] = int(flag.sum())
                metrics["softmax_confirmed_to_edl_recon_or_withhold_ratio"] = float(flag.mean())

            for k, v in metrics.items():
                f.write(f"{k}: {v}\n")

            f.write("\n[Softmax state x EDL state]\n")
            f.write(pd.crosstab(df["softmax_tactical_state"], df["edl_tactical_state"], margins=True).to_string())
            f.write("\n")

            f.write("\n[Softmax report x EDL report]\n")
            f.write(pd.crosstab(df["softmax_report_control"], df["edl_report_control"], margins=True).to_string())
            f.write("\n")

print(f"[DONE] TXT saved to: {OUT_TXT}")
