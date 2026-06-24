"""
IoT Health Monitor - Data Cleaning Pipeline
============================================
Sources:
  1. MIMIC-IV Demo  → icu/chartevents.csv  (wide event log, one row per measurement)
  2. PhysioNet 2019 → training/setA/*.psv   (per-patient PSV files, one row per hour)

Target vitals: Heart Rate (HR), Temperature (Temp), SpO2/O2Sat, Respiration Rate (Resp)
Target labels: normal | critical | device_error
"""

import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MIMIC_CHARTEVENTS_PATH = "chartevents.csv"   # <-- set your path
CHALLENGE2019_DIR      = "challenge2019/"              # <-- set your path
OUTPUT_DIR             = "data/cleaned/"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# MIMIC-IV ITEMID mapping for our 4 vitals
# (from MIMIC-IV d_items.csv — these are the standard ICU chart ITEMIDs)
MIMIC_ITEMIDS = {
    220045: "HR",          # Heart Rate (bpm)
    223761: "Temp",        # Temperature Fahrenheit → will convert to °C
    223762: "Temp",        # Temperature Celsius (alternate)
    220277: "SpO2",        # SpO2 (%)
    224690: "RespRate",    # Respiratory Rate (br/min)
    220210: "RespRate",    # Respiratory Rate (alternate)
}

# ─────────────────────────────────────────────────────────────────────────────
# PHYSIOLOGICAL BOUNDS  (values outside = device error candidate)
# Source: clinical reference ranges + ICU literature
# ─────────────────────────────────────────────────────────────────────────────
PHYS_BOUNDS = {
    "HR":       (0,   300),   # bpm  — >300 physically impossible
    "Temp":     (25,  45),    # °C   — <25 sensor off-body; >45 incompatible with life
    "SpO2":     (50,  100),   # %    — <50 sensor artifact
    "RespRate": (0,   60),    # br/min
}

# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL THRESHOLDS  (inside bounds but clinically alarming)
# Based on SOFA / NEWS2 / SIRS criteria
# ─────────────────────────────────────────────────────────────────────────────
CRITICAL_THRESHOLDS = {
    "HR":       {"low": 40,   "high": 150},
    "Temp":     {"low": 35.0, "high": 39.5},
    "SpO2":     {"low": 90,   "high": 100},  # >100 impossible but caught above
    "RespRate": {"low": 8,    "high": 30},
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def fahrenheit_to_celsius(f):
    return (f - 32) * 5.0 / 9.0

def classify_row(row):
    """
    Returns one of: 'normal' | 'critical' | 'device_error'
    Logic:
      1. If ANY vital is outside hard physiological bounds → device_error
      2. Else if ANY vital is outside clinical thresholds  → critical
      3. Else                                              → normal
    """
    vitals = ["HR", "Temp", "SpO2", "RespRate"]
    present = [v for v in vitals if not pd.isna(row.get(v))]

    if not present:
        return "device_error"   # all NaN → sensor dead

    # Step 1 – hard bounds
    for v in present:
        lo, hi = PHYS_BOUNDS[v]
        if row[v] < lo or row[v] > hi:
            return "device_error"

    # Step 2 – clinical thresholds
    for v in present:
        thresh = CRITICAL_THRESHOLDS[v]
        if row[v] < thresh["low"] or row[v] > thresh["high"]:
            return "critical"

    return "normal"


def add_delta_features(df, vital_cols):
    """Add rate-of-change columns (useful for model later)."""
    for col in vital_cols:
        if col in df.columns:
            df[f"{col}_delta"] = df.groupby("patient_id")[col].diff()
    return df


def flag_suspicious_sequences(df, vital_cols, window=3):
    """
    Flag rows where a vital is stuck (zero std in a rolling window) —
    classic sensor dropout pattern.
    """
    for col in vital_cols:
        if col in df.columns:
            rolled_std = (
                df.groupby("patient_id")[col]
                  .transform(lambda x: x.rolling(window, min_periods=window).std())
            )
            df[f"{col}_stuck"] = (rolled_std == 0).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1.  MIMIC-IV  chartevents.csv  CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_mimic(path: str) -> pd.DataFrame:
    print("\n" + "="*60)
    print("CLEANING: MIMIC-IV chartevents.csv")
    print("="*60)

    # ── 1.1  Load only the columns and items we need ──────────────────────
    print("Loading chartevents.csv (this may take a moment for large files)...")
    chunksize = 500_000
    chunks = []
    for chunk in pd.read_csv(
        path,
        usecols=["subject_id", "stay_id", "charttime", "itemid", "valuenum", "warning"],
        dtype={"itemid": int, "valuenum": float, "warning": float},
        parse_dates=["charttime"],
        chunksize=chunksize,
        low_memory=False,
    ):
        filtered = chunk[chunk["itemid"].isin(MIMIC_ITEMIDS.keys())]
        chunks.append(filtered)

    raw = pd.concat(chunks, ignore_index=True)
    print(f"  Rows after item filter: {len(raw):,}")

    # ── 1.2  Map itemid → vital name ──────────────────────────────────────
    raw["vital"] = raw["itemid"].map(MIMIC_ITEMIDS)

    # ── 1.3  Drop MIMIC's own warning flags (charted as erroneous) ────────
    before = len(raw)
    raw = raw[raw["warning"] != 1]
    print(f"  Dropped {before - len(raw):,} rows flagged by MIMIC 'warning'")

    # ── 1.4  Drop nulls in valuenum ───────────────────────────────────────
    before = len(raw)
    raw = raw.dropna(subset=["valuenum"])
    print(f"  Dropped {before - len(raw):,} rows with null valuenum")

    # ── 1.5  Convert Fahrenheit temp to Celsius ───────────────────────────
    f_mask = (raw["itemid"] == 223761) & (raw["valuenum"] > 45)
    raw.loc[f_mask, "valuenum"] = fahrenheit_to_celsius(raw.loc[f_mask, "valuenum"])
    # Also convert all 223761 (stored as F by MIMIC convention)
    all_f_mask = raw["itemid"] == 223761
    raw.loc[all_f_mask, "valuenum"] = fahrenheit_to_celsius(raw.loc[all_f_mask, "valuenum"])

    # ── 1.6  Pivot: one row per (patient, time), one col per vital ─────────
    pivot = (
        raw.groupby(["subject_id", "stay_id", "charttime", "vital"])["valuenum"]
           .mean()                          # if two readings same timestamp
           .unstack("vital")
           .reset_index()
    )
    # Standardise column names
    rename = {"subject_id": "patient_id", "stay_id": "stay_id",
              "charttime": "timestamp"}
    rename.update({v: v for v in ["HR", "Temp", "SpO2", "RespRate"]})
    pivot = pivot.rename(columns=rename)
    print(f"  After pivot: {len(pivot):,} time-point rows")

    # ── 1.7  Sort by patient + time ───────────────────────────────────────
    pivot = pivot.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)

    # ── 1.8  Remove duplicate timestamps per patient ──────────────────────
    before = len(pivot)
    pivot = pivot.drop_duplicates(subset=["patient_id", "timestamp"])
    print(f"  Dropped {before - len(pivot):,} duplicate timestamps")

    # ── 1.9  Forward-fill short gaps (≤2 consecutive NaN) then cap ────────
    vital_cols = ["HR", "Temp", "SpO2", "RespRate"]
    pivot[vital_cols] = (
        pivot.groupby("patient_id")[vital_cols]
             .transform(lambda x: x.ffill(limit=2))
    )

    # ── 1.10 Add delta & stuck-sensor features ────────────────────────────
    pivot = add_delta_features(pivot, vital_cols)
    pivot = flag_suspicious_sequences(pivot, vital_cols)

    # ── 1.11 Apply physiological bounds (cap impossible values) ───────────
    for col in vital_cols:
        if col in pivot.columns:
            lo, hi = PHYS_BOUNDS[col]
            out_of_bounds = (pivot[col] < lo) | (pivot[col] > hi)
            n_oob = out_of_bounds.sum()
            if n_oob:
                print(f"  {col}: {n_oob} out-of-bounds values found")

    # ── 1.12 Classify labels ──────────────────────────────────────────────
    pivot["label"] = pivot.apply(classify_row, axis=1)
    pivot["source"] = "mimic_iv"

    print(f"\n  Label distribution (MIMIC-IV):")
    print(pivot["label"].value_counts().to_string(index=True))

    return pivot


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PHYSIONET CHALLENGE 2019  CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_challenge2019(data_dir: str) -> pd.DataFrame:
    print("\n" + "="*60)
    print("CLEANING: PhysioNet Challenge 2019")
    print("="*60)

    psv_files = glob.glob(os.path.join(data_dir, "**/*.psv"), recursive=True)
    if not psv_files:
        psv_files = glob.glob(os.path.join(data_dir, "*.psv"))
    print(f"  Found {len(psv_files):,} PSV files")

    if not psv_files:
        print("  ⚠️  No PSV files found. Check CHALLENGE2019_DIR path.")
        return pd.DataFrame()

    dfs = []
    for fp in psv_files:
        patient_id = Path(fp).stem          # filename = patient ID (e.g. p000001)
        try:
            df = pd.read_csv(fp, sep="|", low_memory=False)
            df["patient_id"] = patient_id
            df["hour_index"] = range(len(df))   # each row = 1 hour from ICU admission
            dfs.append(df)
        except Exception as e:
            print(f"  Warning: could not read {fp}: {e}")

    raw = pd.concat(dfs, ignore_index=True)
    print(f"  Total rows loaded: {len(raw):,}")

    # ── 2.1  Select only our target vitals + label + metadata ────────────
    keep_cols = ["patient_id", "hour_index", "HR", "O2Sat", "Temp", "Resp",
                 "Age", "Gender", "ICULOS", "SepsisLabel"]
    raw = raw[[c for c in keep_cols if c in raw.columns]]

    # ── 2.2  Rename to unified schema ─────────────────────────────────────
    raw = raw.rename(columns={
        "O2Sat":      "SpO2",
        "Resp":       "RespRate",
        "SepsisLabel":"sepsis_label",
    })

    # ── 2.3  Coerce numeric types ─────────────────────────────────────────
    vital_cols = ["HR", "Temp", "SpO2", "RespRate"]
    for col in vital_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # ── 2.4  Temperature: Challenge 2019 stores in Celsius already ────────
    # But validate: if most values look like Fahrenheit (>45), convert
    temp_median = raw["Temp"].median()
    if temp_median and temp_median > 45:
        print("  Temp appears to be in Fahrenheit — converting to Celsius")
        raw["Temp"] = fahrenheit_to_celsius(raw["Temp"])

    # ── 2.5  Null analysis ────────────────────────────────────────────────
    print("\n  Null % per vital:")
    for col in vital_cols:
        if col in raw.columns:
            pct = raw[col].isna().mean() * 100
            print(f"    {col}: {pct:.1f}%")

    # ── 2.6  Forward-fill within patient (≤2 steps) ───────────────────────
    raw[vital_cols] = (
        raw.groupby("patient_id")[vital_cols]
           .transform(lambda x: x.ffill(limit=2))
    )

    # ── 2.7  Drop rows where ALL vitals are still NaN ─────────────────────
    before = len(raw)
    raw = raw.dropna(subset=vital_cols, how="all")
    print(f"\n  Dropped {before - len(raw):,} all-NaN vital rows")

    # ── 2.8  Add delta & stuck-sensor features ────────────────────────────
    raw = raw.sort_values(["patient_id", "hour_index"]).reset_index(drop=True)
    raw = add_delta_features(raw, vital_cols)
    raw = flag_suspicious_sequences(raw, vital_cols)

    # ── 2.9  Classify labels ──────────────────────────────────────────────
    # Use physiological + device error logic for base label,
    # then override with sepsis_label if sepsis is known
    raw["label"] = raw.apply(classify_row, axis=1)

    # Rows confirmed sepsis (sepsis_label=1) → override to 'critical' 
    # (unless already 'device_error', which takes priority)
    if "sepsis_label" in raw.columns:
        sepsis_rows = (raw["sepsis_label"] == 1) & (raw["label"] != "device_error")
        raw.loc[sepsis_rows, "label"] = "critical"

    raw["source"] = "challenge2019"
    raw = raw.rename(columns={"hour_index": "timestamp"})  # numeric hour index

    print(f"\n  Label distribution (Challenge 2019):")
    print(raw["label"].value_counts().to_string(index=True))

    return raw


# ─────────────────────────────────────────────────────────────────────────────
# 3.  MERGE & FINAL CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def merge_and_finalize(mimic_df: pd.DataFrame, c2019_df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "="*60)
    print("MERGING DATASETS")
    print("="*60)

    vital_cols = ["HR", "Temp", "SpO2", "RespRate"]
    common_cols = ["patient_id", "timestamp", "HR", "Temp", "SpO2", "RespRate",
                   "HR_delta", "Temp_delta", "SpO2_delta", "RespRate_delta",
                   "HR_stuck", "Temp_stuck", "SpO2_stuck", "RespRate_stuck",
                   "label", "source"]

    frames = []
    if mimic_df is not None and len(mimic_df):
        available = [c for c in common_cols if c in mimic_df.columns]
        frames.append(mimic_df[available])
    if c2019_df is not None and len(c2019_df):
        available = [c for c in common_cols if c in c2019_df.columns]
        frames.append(c2019_df[available])

    if not frames:
        print("No data to merge!")
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    print(f"  Combined rows: {len(merged):,}")

    # ── 3.1  IQR-based outlier detection (per vital) ──────────────────────
    # Values that survive hard bounds but are extreme → mark device_error
    print("\n  IQR outlier detection:")
    for col in vital_cols:
        if col not in merged.columns:
            continue
        Q1 = merged[col].quantile(0.01)
        Q3 = merged[col].quantile(0.99)
        IQR = Q3 - Q1
        fence_lo = Q1 - 3 * IQR
        fence_hi = Q3 + 3 * IQR
        extreme = (merged[col] < fence_lo) | (merged[col] > fence_hi)
        n_extreme = extreme.sum()
        if n_extreme:
            print(f"    {col}: {n_extreme} extreme outliers → device_error")
            merged.loc[extreme & (merged["label"] != "device_error"), "label"] = "device_error"

    # ── 3.2  Drop remaining rows where ≥3 vitals are NaN ─────────────────
    before = len(merged)
    null_count = merged[vital_cols].isna().sum(axis=1)
    merged = merged[null_count < 3]
    print(f"\n  Dropped {before - len(merged):,} rows missing ≥3 vitals")

    # ── 3.3  Final label stats ─────────────────────────────────────────────
    print("\n  ── Final Label Distribution ──")
    vc = merged["label"].value_counts()
    total = len(merged)
    for lbl, cnt in vc.items():
        print(f"    {lbl:<15}: {cnt:>8,}  ({cnt/total*100:.1f}%)")

    # ── 3.4  Save outputs ────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "cleaned_vitals.csv")
    merged.to_csv(out_path, index=False)
    print(f"\n  ✅  Saved: {out_path}")

    # Also save per-class subsets for balanced training later
    for lbl in merged["label"].unique():
        subset = merged[merged["label"] == lbl]
        subset.to_csv(os.path.join(OUTPUT_DIR, f"cleaned_{lbl}.csv"), index=False)

    return merged


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DATA QUALITY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_quality_report(df: pd.DataFrame):
    if df is None or len(df) == 0:
        return

    vital_cols = ["HR", "Temp", "SpO2", "RespRate"]
    print("\n" + "="*60)
    print("DATA QUALITY REPORT")
    print("="*60)

    print(f"\n  Total records : {len(df):,}")
    print(f"  Unique patients: {df['patient_id'].nunique():,}")
    print(f"  Sources: {df['source'].value_counts().to_dict()}")

    print("\n  Vital Statistics:")
    for col in vital_cols:
        if col in df.columns:
            s = df[col].describe()
            print(f"\n  {col}:")
            print(f"    count={s['count']:.0f}  mean={s['mean']:.2f}  "
                  f"std={s['std']:.2f}  min={s['min']:.2f}  max={s['max']:.2f}")
            print(f"    null%={(df[col].isna().mean()*100):.1f}%")

    print("\n  Stuck-sensor flags:")
    for col in vital_cols:
        stuck_col = f"{col}_stuck"
        if stuck_col in df.columns:
            n = df[stuck_col].sum()
            print(f"    {col}: {n:,} stuck readings ({n/len(df)*100:.1f}%)")

    print("\n  Label distribution:")
    vc = df["label"].value_counts()
    for lbl, cnt in vc.items():
        bar = "█" * int(cnt / len(df) * 40)
        print(f"    {lbl:<15} {cnt:>8,}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    mimic_df   = None
    c2019_df   = None

    # Run MIMIC-IV cleaning if file exists
    if os.path.exists(MIMIC_CHARTEVENTS_PATH):
        mimic_df = clean_mimic(MIMIC_CHARTEVENTS_PATH)
    else:
        print(f"\n⚠️  MIMIC chartevents.csv not found at: {MIMIC_CHARTEVENTS_PATH}")
        print("   Update MIMIC_CHARTEVENTS_PATH at the top of this script.")

    # Run Challenge 2019 cleaning if directory exists
    if os.path.exists(CHALLENGE2019_DIR):
        c2019_df = clean_challenge2019(CHALLENGE2019_DIR)
    else:
        print(f"\n⚠️  Challenge 2019 directory not found at: {CHALLENGE2019_DIR}")
        print("   Update CHALLENGE2019_DIR at the top of this script.")

    # Merge
    final_df = merge_and_finalize(mimic_df, c2019_df)

    # Quality report
    print_quality_report(final_df)

    print("\n✅  Cleaning complete. Next step: run model_training.py")