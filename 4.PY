# ============================================================
# check_softmax_edl_bias_audit.py
#
# Purpose:
#   A) Check CSV existence and columns
#   B) Inspect softmax_edl_summary.csv
#   C) Inspect softmax_edl_frame_comparison.csv
#
# Run:
#   cd C:\Users\82108\Desktop\battlefi_local_sim
#   python check_softmax_edl_bias_audit.py
# ============================================================

from pathlib import Path
import pandas as pd


# ============================================================
# Paths
# ============================================================
BASE_DIR = Path(r"C:\Users\82108\Desktop\battlefi_local_sim")
OUT_DIR = BASE_DIR / "softmax_valtuned_edl_scan_compare_outputs"

SUMMARY_CSV = OUT_DIR / "softmax_edl_summary.csv"
COMPARE_CSV = OUT_DIR / "softmax_edl_frame_comparison.csv"


# ============================================================
# Utility
# ============================================================
def print_bar(title: str):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def show_basic_info(name: str, df: pd.DataFrame):
    print_bar(f"A) BASIC CHECK: {name}")
    print("shape:", df.shape)
    print("\ncolumns:")
    for c in df.columns:
        print(" -", c)
    print("\nhead:")
    print(df.head())


# ============================================================
# A) Load files
# ============================================================
summary_df = safe_read_csv(SUMMARY_CSV)
compare_df = safe_read_csv(COMPARE_CSV)

show_basic_info("softmax_edl_summary.csv", summary_df)
show_basic_info("softmax_edl_frame_comparison.csv", compare_df)


# ============================================================
# B) Summary CSV inspection
# ============================================================
print_bar("B) SUMMARY CSV CONTENT")

print(summary_df)

print("\n[SUMMARY DF dtypes]")
print(summary_df.dtypes)


# ============================================================
# C) Frame-level bias audit
# ============================================================
print_bar("C) FRAME-LEVEL BIAS AUDIT")

df = compare_df.copy()

# ------------------------------------------------------------
# 1) Find likely column names automatically
# ------------------------------------------------------------
print("\n[Column candidates]")

for keyword in [
    "image", "frame", "mode",
    "soft", "edl",
    "state", "control", "report",
    "conf", "unc", "margin", "evidence"
]:
    cols = [c for c in df.columns if keyword.lower() in c.lower()]
    print(f"{keyword:>10}:", cols)


# ------------------------------------------------------------
# 2) Manually define expected columns
#    If your CSV uses different names, update here after seeing candidates.
# ------------------------------------------------------------
CANDIDATES = {
    "soft_state": [
        "softmax_tactical_state",
        "soft_tactical_state",
        "soft_state",
        "softmax_state",
    ],
    "edl_state": [
        "edl_tactical_state",
        "edl_state",
    ],
    "soft_control": [
        "softmax_report_control",
        "soft_report_control",
        "soft_control",
        "softmax_control",
    ],
    "edl_control": [
        "edl_report_control",
        "edl_control",
    ],
    "soft_conf": [
        "softmax_confidence",
        "soft_confidence",
        "soft_conf",
    ],
    "edl_conf": [
        "edl_confidence",
        "edl_conf",
    ],
    "soft_unc": [
        "softmax_uncertainty",
        "soft_uncertainty",
        "soft_unc",
    ],
    "edl_unc": [
        "edl_uncertainty",
        "edl_unc",
    ],
    "image": [
        "image",
        "image_name",
        "frame",
        "frame_name",
        "filename",
    ],
    "mode": [
        "mode",
        "scan_mode",
    ],
}


def pick_col(df: pd.DataFrame, candidates: list[str], required: bool = False):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of these columns found: {candidates}")
    return None


soft_state_col = pick_col(df, CANDIDATES["soft_state"], required=True)
edl_state_col = pick_col(df, CANDIDATES["edl_state"], required=True)
soft_control_col = pick_col(df, CANDIDATES["soft_control"], required=True)
edl_control_col = pick_col(df, CANDIDATES["edl_control"], required=True)

soft_conf_col = pick_col(df, CANDIDATES["soft_conf"])
edl_conf_col = pick_col(df, CANDIDATES["edl_conf"])
soft_unc_col = pick_col(df, CANDIDATES["soft_unc"])
edl_unc_col = pick_col(df, CANDIDATES["edl_unc"])

image_col = pick_col(df, CANDIDATES["image"])
mode_col = pick_col(df, CANDIDATES["mode"])

print("\n[Selected columns]")
print("soft_state_col  =", soft_state_col)
print("edl_state_col   =", edl_state_col)
print("soft_control_col=", soft_control_col)
print("edl_control_col =", edl_control_col)
print("soft_conf_col   =", soft_conf_col)
print("edl_conf_col    =", edl_conf_col)
print("soft_unc_col    =", soft_unc_col)
print("edl_unc_col     =", edl_unc_col)
print("image_col       =", image_col)
print("mode_col        =", mode_col)


# ------------------------------------------------------------
# 3) Count distributions
# ------------------------------------------------------------
print_bar("C-1) TACTICAL STATE DISTRIBUTION")

print("\n[Softmax tactical_state]")
print(df[soft_state_col].value_counts(dropna=False))

print("\n[EDL tactical_state]")
print(df[edl_state_col].value_counts(dropna=False))


print_bar("C-2) REPORT CONTROL DISTRIBUTION")

print("\n[Softmax report_control]")
print(df[soft_control_col].value_counts(dropna=False))

print("\n[EDL report_control]")
print(df[edl_control_col].value_counts(dropna=False))


# ------------------------------------------------------------
# 4) Uncertainty / confidence statistics
# ------------------------------------------------------------
print_bar("C-3) CONFIDENCE / UNCERTAINTY STATISTICS")

for label, col in [
    ("softmax_confidence", soft_conf_col),
    ("edl_confidence", edl_conf_col),
    ("softmax_uncertainty", soft_unc_col),
    ("edl_uncertainty", edl_unc_col),
]:
    if col is not None:
        print(f"\n[{label}: {col}]")
        print(df[col].describe())
    else:
        print(f"\n[{label}] column not found")


# ------------------------------------------------------------
# 5) Main bias audit indicators
# ------------------------------------------------------------
print_bar("C-4) MAIN BIAS AUDIT INDICATORS")

df["soft_confirmed"] = df[soft_state_col].eq("confirmed_enemy_contact")
df["edl_confirmed"] = df[edl_state_col].eq("confirmed_enemy_contact")

df["soft_withhold"] = df[soft_control_col].eq("withhold_decision")
df["edl_withhold"] = df[edl_control_col].eq("withhold_decision")

df["edl_recon"] = df[edl_control_col].eq("request_additional_recon")
df["edl_probable"] = df[edl_control_col].eq("report_probable")
df["edl_confirm_report"] = df[edl_control_col].eq("report_confirmed")

df["soft_confirmed_to_edl_recon_or_withhold"] = (
    df["soft_confirmed"] & (df["edl_recon"] | df["edl_withhold"])
)

n = len(df)

metrics = {
    "N": n,
    "soft_confirmed_count": int(df["soft_confirmed"].sum()),
    "soft_confirmed_ratio": float(df["soft_confirmed"].mean()),
    "edl_confirmed_count": int(df["edl_confirmed"].sum()),
    "edl_confirmed_ratio": float(df["edl_confirmed"].mean()),
    "soft_withhold_count": int(df["soft_withhold"].sum()),
    "soft_withhold_ratio": float(df["soft_withhold"].mean()),
    "edl_recon_count": int(df["edl_recon"].sum()),
    "edl_recon_ratio": float(df["edl_recon"].mean()),
    "edl_report_probable_count": int(df["edl_probable"].sum()),
    "edl_report_confirmed_count": int(df["edl_confirm_report"].sum()),
    "soft_confirmed_to_edl_recon_or_withhold_count": int(
        df["soft_confirmed_to_edl_recon_or_withhold"].sum()
    ),
    "soft_confirmed_to_edl_recon_or_withhold_ratio": float(
        df["soft_confirmed_to_edl_recon_or_withhold"].mean()
    ),
}

for k, v in metrics.items():
    print(f"{k}: {v}")


# ------------------------------------------------------------
# 6) Cross-tab: state and report-control relationships
# ------------------------------------------------------------
print_bar("C-5) CROSS-TABS")

print("\n[Softmax state x EDL state]")
print(pd.crosstab(df[soft_state_col], df[edl_state_col], margins=True))

print("\n[Softmax report_control x EDL report_control]")
print(pd.crosstab(df[soft_control_col], df[edl_control_col], margins=True))

print("\n[Softmax state x Softmax report_control]")
print(pd.crosstab(df[soft_state_col], df[soft_control_col], margins=True))

print("\n[EDL state x EDL report_control]")
print(pd.crosstab(df[edl_state_col], df[edl_control_col], margins=True))


# ------------------------------------------------------------
# 7) Extract paper-useful subsets
# ------------------------------------------------------------
print_bar("C-6) PAPER-USEFUL SUBSETS")

subset_cols = []
for c in [image_col, mode_col, soft_state_col, soft_control_col, soft_conf_col, soft_unc_col,
          edl_state_col, edl_control_col, edl_conf_col, edl_unc_col]:
    if c is not None and c not in subset_cols:
        subset_cols.append(c)

# Case 1: Softmax says confirmed, EDL lowers to recon/withhold
case1 = df[df["soft_confirmed_to_edl_recon_or_withhold"]].copy()
print("\n[Case 1] Softmax confirmed -> EDL recon/withhold")
print("count:", len(case1))
print(case1[subset_cols].head(10))

# Case 2: Both say confirmed at tactical state, but EDL does not report confirmed
case2 = df[
    df["soft_confirmed"]
    & df["edl_confirmed"]
    & ~df["edl_confirm_report"]
].copy()
print("\n[Case 2] Both tactical confirmed, but EDL does NOT report_confirmed")
print("count:", len(case2))
print(case2[subset_cols].head(10))

# Case 3: EDL report_confirmed rare cases
case3 = df[df["edl_confirm_report"]].copy()
print("\n[Case 3] EDL report_confirmed cases")
print("count:", len(case3))
if len(case3) > 0:
    print(case3[subset_cols].head(10))


# ------------------------------------------------------------
# 8) Save clean audit outputs
# ------------------------------------------------------------
AUDIT_OUT = OUT_DIR / "paper_bias_audit_from_frame_comparison.csv"
METRIC_OUT = OUT_DIR / "paper_bias_audit_metrics.csv"
CASE1_OUT = OUT_DIR / "paper_case_softmax_confirmed_edl_recon_or_withhold.csv"
CASE2_OUT = OUT_DIR / "paper_case_both_confirmed_edl_not_report_confirmed.csv"

df.to_csv(AUDIT_OUT, index=False, encoding="utf-8-sig")
pd.DataFrame([metrics]).to_csv(METRIC_OUT, index=False, encoding="utf-8-sig")
case1[subset_cols].to_csv(CASE1_OUT, index=False, encoding="utf-8-sig")
case2[subset_cols].to_csv(CASE2_OUT, index=False, encoding="utf-8-sig")

print_bar("DONE")
print("Saved audit CSV:", AUDIT_OUT)
print("Saved metrics CSV:", METRIC_OUT)
print("Saved case1 CSV:", CASE1_OUT)
print("Saved case2 CSV:", CASE2_OUT)