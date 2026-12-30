"""CSV-only ML pipeline, complete Indian exam catalog, training script, and prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from exam_purposes import EXAM_PURPOSES

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "2.Dataset.txt"
MODEL_ARTIFACT_PATH = BASE_DIR / "mark_model.joblib"

LEARNER_TYPES: list[str] = ["Topper", "Average Student", "Slow Learner"]

CATEGORICAL_FEATURES = ["exam_category", "exam_sub_category", "learner_type"]
LINEAR_NUMERIC_FEATURES = ["study_days", "daily_study_hours"]
LOG_NUMERIC_FEATURES = ["total_study_hours"]
ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + LINEAR_NUMERIC_FEATURES + LOG_NUMERIC_FEATURES
TARGET_COL = "mark_pct"


FIXED_QUALIFYING = "Fixed Minimum Qualifying"
ESTIMATED_CUTOFF = "Estimated Typical Cutoff (General/UR)"


def _cfg(
    total_marks: float,
    pass_percent: float,
    negative_marking: float,
    neg_enabled: bool,
    default_days: int,
    default_daily_hours: float,
    cutoff_basis: str = ESTIMATED_CUTOFF,
    cutoff_note: str = "",
) -> dict[str, Any]:
    return {
        "total_marks": float(total_marks),
        "pass_percent": float(pass_percent),
        "negative_marking": float(negative_marking),
        "neg_enabled": bool(neg_enabled),
        "default_days": int(default_days),
        "default_daily_hours": float(default_daily_hours),
        "cutoff_basis": cutoff_basis,
        "cutoff_note": cutoff_note,
    }


# Complete exam catalog: exam_category -> exam_sub_category -> exam_type -> default config
EXAM_CATALOG: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
    "School": {
        "School Exams": {
            "Class Test": _cfg(20, 35.0, 0.0, False, 5, 2.5, FIXED_QUALIFYING),
            "Monthly Test": _cfg(25, 36.0, 0.0, False, 7, 3.0, FIXED_QUALIFYING),
            "Unit Test": _cfg(50, 36.0, 0.0, False, 10, 3.5, FIXED_QUALIFYING),
            "Internal Assessment": _cfg(20, 40.0, 0.0, False, 7, 2.5, FIXED_QUALIFYING),
            "Quarterly": _cfg(100, 35.0, 0.0, False, 14, 4.0, FIXED_QUALIFYING),
            "Half-Yearly": _cfg(100, 35.0, 0.0, False, 14, 4.5, FIXED_QUALIFYING),
            "Board Exam (10th)": _cfg(100, 35.0, 0.0, False, 21, 5.0, FIXED_QUALIFYING),
            "Board Exam (12th)": _cfg(100, 35.0, 0.0, False, 21, 5.5, FIXED_QUALIFYING),
        },
    },
    "College": {
        "College Exams": {
            "Internal Assessment": _cfg(25, 40.0, 0.0, False, 7, 3.0, FIXED_QUALIFYING),
            "Assignment/Seminar": _cfg(20, 50.0, 0.0, False, 5, 2.5, FIXED_QUALIFYING),
            "Lab/Practical": _cfg(50, 50.0, 0.0, False, 8, 3.5, FIXED_QUALIFYING),
            "Model Exam": _cfg(100, 50.0, 0.0, False, 14, 4.5, FIXED_QUALIFYING),
            "Semester Exam": _cfg(100, 50.0, 0.0, False, 20, 5.0, FIXED_QUALIFYING),
        },
    },
    "Government": {
        "UPSC": {
            "Civil Services (IAS/IPS/IFS)": _cfg(
                200, 46.0, 0.66, True, 120, 7.5, ESTIMATED_CUTOFF,
                "GS Prelims typical UR cutoff ~45%–47% (CSAT Paper II is 33% qualifying).",
            ),
            "Engineering Services (ESE/IES)": _cfg(200, 48.0, 0.66, True, 100, 7.0, ESTIMATED_CUTOFF),
            "Indian Forest Service (IFoS)": _cfg(200, 50.0, 0.66, True, 110, 7.0, ESTIMATED_CUTOFF),
            "CDS": _cfg(100, 39.0, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF, "Typical CDS cutoff ~35%–43% depending on academy."),
            "NDA/NA": _cfg(300, 37.5, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF, "Typical NDA written cutoff ~35%–40%."),
            "CAPF (AC)": _cfg(250, 48.0, 0.66, True, 75, 6.0, ESTIMATED_CUTOFF),
            "Combined Medical Services (CMS)": _cfg(250, 52.0, 0.66, True, 75, 6.0, ESTIMATED_CUTOFF),
            "IES/ISS": _cfg(200, 48.0, 0.66, True, 90, 6.5, ESTIMATED_CUTOFF),
            "Combined Geo-Scientist": _cfg(100, 45.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "EPFO (EO/AO/APFC)": _cfg(300, 55.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
        },
        "SSC": {
            "SSC CGL": _cfg(200, 70.0, 0.50, True, 75, 6.5, ESTIMATED_CUTOFF, "Tier 1 typical General/UR cutoff ~68%–75%."),
            "SSC CHSL": _cfg(200, 72.0, 0.50, True, 60, 6.0, ESTIMATED_CUTOFF, "Tier 1 typical General/UR cutoff ~68%–75%."),
            "SSC MTS": _cfg(150, 68.0, 0.33, True, 45, 5.0, ESTIMATED_CUTOFF),
            "SSC GD Constable": _cfg(160, 65.0, 0.25, True, 45, 5.0, ESTIMATED_CUTOFF),
            "SSC JE": _cfg(200, 62.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "SSC CPO (SI)": _cfg(200, 64.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "SSC Stenographer (Grade C & D)": _cfg(200, 66.0, 0.25, True, 60, 5.5, ESTIMATED_CUTOFF),
            "SSC JHT": _cfg(200, 60.0, 0.25, True, 60, 5.5, ESTIMATED_CUTOFF),
            "SSC Selection Post": _cfg(200, 65.0, 0.50, True, 50, 5.5, ESTIMATED_CUTOFF),
            "SSC Scientific Assistant": _cfg(200, 60.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
        },
        "Banking & Finance": {
            "IBPS PO": _cfg(100, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF, "Prelims typical UR cutoff ~55%–62%."),
            "IBPS Clerk": _cfg(100, 68.0, 0.25, True, 50, 5.5, ESTIMATED_CUTOFF, "Prelims typical UR cutoff ~62%–72%."),
            "IBPS SO": _cfg(125, 55.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "IBPS RRB (Officer & Assistant)": _cfg(80, 65.0, 0.25, True, 50, 5.5, ESTIMATED_CUTOFF),
            "SBI PO": _cfg(100, 60.0, 0.25, True, 75, 6.5, ESTIMATED_CUTOFF, "Prelims typical UR cutoff ~55%–65%."),
            "SBI Clerk": _cfg(100, 70.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF, "Prelims typical UR cutoff ~65%–75%."),
            "SBI SO": _cfg(100, 55.0, 0.25, True, 50, 5.5, ESTIMATED_CUTOFF),
            "RBI Grade B": _cfg(200, 52.0, 0.25, True, 90, 7.0, ESTIMATED_CUTOFF),
            "RBI Assistant": _cfg(100, 75.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "NABARD Grade A/B": _cfg(200, 55.0, 0.25, True, 75, 6.5, ESTIMATED_CUTOFF),
            "SIDBI Grade A": _cfg(200, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "NHB Officer": _cfg(200, 56.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "Cooperative Bank Exams": _cfg(100, 60.0, 0.25, True, 45, 5.0, ESTIMATED_CUTOFF),
        },
        "Insurance": {
            "LIC AAO": _cfg(70, 65.0, 0.0, False, 60, 6.0, ESTIMATED_CUTOFF),
            "LIC ADO": _cfg(70, 62.0, 0.0, False, 50, 5.5, ESTIMATED_CUTOFF),
            "LIC Assistant": _cfg(100, 70.0, 0.0, False, 50, 5.5, ESTIMATED_CUTOFF),
            "NIACL AO": _cfg(100, 68.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "NIACL Assistant": _cfg(100, 72.0, 0.25, True, 50, 5.5, ESTIMATED_CUTOFF),
            "OICL AO": _cfg(100, 66.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "UIIC AO": _cfg(200, 60.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "GIC Officer": _cfg(150, 60.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
        },
        "Railways": {
            "RRB NTPC": _cfg(100, 70.0, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF, "Typical CBT cutoff ~65%–75% depending on zone."),
            "RRB Group D": _cfg(100, 65.0, 0.33, True, 45, 5.0, ESTIMATED_CUTOFF, "Typical CBT cutoff ~65%–75% depending on zone."),
            "RRB ALP": _cfg(75, 56.0, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF),
            "RRB JE": _cfg(100, 64.0, 0.33, True, 60, 6.0, ESTIMATED_CUTOFF),
            "RPF Constable": _cfg(120, 64.0, 0.33, True, 45, 5.0, ESTIMATED_CUTOFF),
            "RPF SI": _cfg(120, 68.0, 0.33, True, 55, 5.5, ESTIMATED_CUTOFF),
            "Metro Rail Exams": _cfg(120, 60.0, 0.33, True, 50, 5.5, ESTIMATED_CUTOFF),
        },
        "Defence & Paramilitary": {
            "AFCAT": _cfg(300, 52.0, 0.33, True, 45, 5.0, ESTIMATED_CUTOFF),
            "Indian Navy (INET / SSR / MR / SSC Officer)": _cfg(100, 50.0, 0.25, True, 45, 5.0, ESTIMATED_CUTOFF),
            "Indian Army Agniveer (GD/Tech/Clerk)": _cfg(100, 55.0, 0.25, True, 40, 4.5, ESTIMATED_CUTOFF),
            "Indian Air Force Agniveer Vayu (X & Y)": _cfg(70, 55.0, 0.25, True, 45, 5.0, ESTIMATED_CUTOFF),
            "Indian Coast Guard (Navik/Yantrik)": _cfg(60, 58.0, 0.0, False, 40, 4.5, ESTIMATED_CUTOFF),
            "Territorial Army": _cfg(100, 50.0, 0.33, True, 45, 5.0, FIXED_QUALIFYING, "Official minimum qualifying score is 50%."),
            "JAG": _cfg(100, 55.0, 0.0, False, 45, 5.0, ESTIMATED_CUTOFF),
            "MNS": _cfg(150, 56.0, 0.0, False, 50, 5.5, ESTIMATED_CUTOFF),
        },
        "Engineering, Research & PSUs": {
            "GATE": _cfg(100, 30.0, 0.33, True, 90, 6.5, ESTIMATED_CUTOFF, "Qualifying cutoff ~25%–35%; PSU shortlist cutoff is typically higher."),
            "ISRO Scientist/Engineer": _cfg(240, 65.0, 0.33, True, 90, 6.5, ESTIMATED_CUTOFF, "Typical written screening cutoff ~60%–70%."),
            "DRDO Scientist": _cfg(300, 65.0, 0.0, False, 75, 6.5, ESTIMATED_CUTOFF, "Typical written screening cutoff ~60%–70%."),
            "BARC": _cfg(300, 58.0, 0.33, True, 75, 6.5, ESTIMATED_CUTOFF),
            "NIELIT/NIC": _cfg(120, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "NTPC": _cfg(100, 60.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "IOCL": _cfg(100, 60.0, 0.0, False, 60, 6.0, ESTIMATED_CUTOFF),
            "ONGC": _cfg(100, 58.0, 0.0, False, 60, 6.0, ESTIMATED_CUTOFF),
            "BHEL": _cfg(150, 60.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "BEL": _cfg(125, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "PGCIL": _cfg(170, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "Coal India": _cfg(200, 60.0, 0.0, False, 60, 6.0, ESTIMATED_CUTOFF),
            "GAIL": _cfg(100, 60.0, 0.0, False, 60, 6.0, ESTIMATED_CUTOFF),
            "FCI": _cfg(100, 62.0, 0.25, True, 50, 5.5, ESTIMATED_CUTOFF),
        },
        "TNPSC & TN State": {
            "TNPSC Group 1": _cfg(300, 30.0, 0.0, False, 90, 6.5, FIXED_QUALIFYING, "Minimum qualifying is 30% (90/300); safe selection cutoff is typically much higher."),
            "TNPSC Group 2 & 2A": _cfg(300, 30.0, 0.0, False, 60, 6.0, FIXED_QUALIFYING, "Minimum qualifying is 30% (90/300); safe selection cutoff is typically higher."),
            "TNPSC Group 4 & VAO": _cfg(300, 30.0, 0.0, False, 60, 5.5, FIXED_QUALIFYING, "Minimum qualifying is 30% (90/300); safe selection cutoff is typically higher."),
            "TNPSC Group 3": _cfg(300, 30.0, 0.0, False, 50, 5.5, FIXED_QUALIFYING, "Minimum qualifying is 30% (90/300); safe selection cutoff is typically higher."),
            "TNUSRB (SI & Police Constable)": _cfg(140, 55.0, 0.0, False, 45, 5.0, ESTIMATED_CUTOFF),
            "TRB (PG/BT/Assistant)": _cfg(150, 55.0, 0.0, False, 60, 5.5, ESTIMATED_CUTOFF),
            "TANCET": _cfg(100, 45.0, 0.33, True, 45, 5.0, ESTIMATED_CUTOFF),
            "TNEB/TANGEDCO": _cfg(100, 55.0, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF),
        },
        "Other State PSCs & Boards": {
            "UPPSC": _cfg(200, 52.0, 0.33, True, 90, 6.5, ESTIMATED_CUTOFF),
            "BPSC": _cfg(150, 60.0, 0.33, True, 90, 6.5, ESTIMATED_CUTOFF),
            "MPSC": _cfg(200, 52.0, 0.25, True, 90, 6.5, ESTIMATED_CUTOFF),
            "GPSC": _cfg(200, 50.0, 0.30, True, 75, 6.0, ESTIMATED_CUTOFF),
            "KPSC (Karnataka)": _cfg(200, 52.0, 0.25, True, 75, 6.0, ESTIMATED_CUTOFF),
            "KPSC (Kerala)": _cfg(100, 58.0, 0.33, True, 60, 5.5, ESTIMATED_CUTOFF),
            "APPSC": _cfg(240, 48.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "TSPSC": _cfg(150, 52.0, 0.0, False, 75, 6.0, ESTIMATED_CUTOFF),
            "WBPSC": _cfg(200, 54.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "RPSC": _cfg(200, 48.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "MPPSC": _cfg(200, 62.0, 0.0, False, 75, 6.0, ESTIMATED_CUTOFF),
            "HPSC": _cfg(100, 56.0, 0.25, True, 75, 6.0, ESTIMATED_CUTOFF),
            "JKPSC": _cfg(200, 48.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "OPSC": _cfg(200, 50.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "PPSC": _cfg(200, 54.0, 0.25, True, 75, 6.0, ESTIMATED_CUTOFF),
            "DSSSB": _cfg(200, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "State Engineering Services (SES)": _cfg(200, 52.0, 0.33, True, 75, 6.0, ESTIMATED_CUTOFF),
            "State Police SI/Constable": _cfg(100, 58.0, 0.25, True, 45, 5.0, ESTIMATED_CUTOFF),
        },
        "Teaching & Academic": {
            "CTET": _cfg(150, 60.0, 0.0, False, 45, 4.5, FIXED_QUALIFYING, "Qualifying score: 60% (90/150) General; 55% reserved categories."),
            "State TET (TNTET, etc.)": _cfg(150, 60.0, 0.0, False, 45, 4.5, FIXED_QUALIFYING, "Qualifying score: 60% (90/150) General; 55% reserved categories."),
            "UGC-NET": _cfg(300, 54.0, 0.0, False, 75, 6.0, ESTIMATED_CUTOFF),
            "CSIR-NET": _cfg(200, 50.0, 0.25, True, 75, 6.5, ESTIMATED_CUTOFF),
            "KVS": _cfg(180, 62.0, 0.0, False, 60, 5.5, ESTIMATED_CUTOFF),
            "NVS": _cfg(150, 60.0, 0.25, True, 60, 5.5, ESTIMATED_CUTOFF),
            "EMRS": _cfg(150, 58.0, 0.25, True, 60, 5.5, ESTIMATED_CUTOFF),
        },
        "Judiciary & Law / Other": {
            "State Judicial Services": _cfg(200, 55.0, 0.25, True, 90, 7.0, ESTIMATED_CUTOFF),
            "CLAT PG (Govt/PSU)": _cfg(120, 55.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "CBI Recruitment": _cfg(200, 58.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
            "IB ACIO": _cfg(100, 62.0, 0.25, True, 60, 6.0, ESTIMATED_CUTOFF),
        },
    },
    "Private": {
        "Private & Competitive": {
            "Placement Tests": _cfg(100, 60.0, 0.0, False, 15, 4.0, ESTIMATED_CUTOFF),
            "Coding/Aptitude Assessments": _cfg(100, 65.0, 0.25, False, 20, 4.5, ESTIMATED_CUTOFF),
            "Company-specific Exams": _cfg(100, 65.0, 0.25, False, 14, 4.0, ESTIMATED_CUTOFF),
            "Certifications": _cfg(1000, 72.0, 0.0, False, 30, 4.5, FIXED_QUALIFYING),
        },
    },
}


@dataclass(frozen=True)
class PredictionResult:
    exam_category: str
    exam_sub_category: str
    learner_type: str
    study_days: int
    daily_study_hours: float
    total_study_hours: float
    raw_mark: float
    raw_pct: float
    penalty: float
    predicted_mark: float
    predicted_pct: float
    passing_marks: float
    cutoff_pct: float
    total_marks: float
    margin_marks: float
    status: str
    tone: str  # "success" | "info" | "warning" | "error"
    study_tip: str


def get_categories() -> list[str]:
    return list(EXAM_CATALOG.keys())


def get_sub_categories(category: str) -> list[str]:
    return list(EXAM_CATALOG.get(category, {}).keys())


def get_exam_types(category: str, sub_category: str = "All") -> list[str]:
    cat_map = EXAM_CATALOG.get(category, {})
    if sub_category != "All" and sub_category in cat_map:
        return list(cat_map[sub_category].keys())
    items: list[str] = []
    for sub_map in cat_map.values():
        items.extend(sub_map.keys())
    return items


def find_sub_category(category: str, exam_type: str) -> str:
    for sub_cat, sub_map in EXAM_CATALOG.get(category, {}).items():
        if exam_type in sub_map:
            return sub_cat
    return category


def get_exam_defaults(category: str, exam_type: str) -> dict[str, Any]:
    for sub_map in EXAM_CATALOG.get(category, {}).values():
        if exam_type in sub_map:
            return dict(sub_map[exam_type])
    return _cfg(100, 40.0, 0.0, False, 14, 4.0, ESTIMATED_CUTOFF)


def get_exam_defaults_from_df(df: pd.DataFrame, category: str, exam_type: str) -> dict[str, Any]:
    """Pull default total_marks, pass_percent, negative_marking, cutoff_basis, and exam_purpose from CSV."""
    defaults = get_exam_defaults(category, exam_type)
    defaults["exam_purpose"] = EXAM_PURPOSES.get(exam_type, "")
    if df is not None and not df.empty and {"exam_category", "exam_type"}.issubset(df.columns):
        subset = df[(df["exam_category"] == category) & (df["exam_type"] == exam_type)]
        if not subset.empty:
            row = subset.iloc[-1]
            if "total_marks" in row and pd.notna(row["total_marks"]):
                defaults["total_marks"] = float(row["total_marks"])
            if "pass_percent" in row and pd.notna(row["pass_percent"]):
                defaults["pass_percent"] = float(row["pass_percent"])
            if "negative_marking" in row and pd.notna(row["negative_marking"]):
                neg = float(row["negative_marking"])
                defaults["negative_marking"] = neg
                defaults["neg_enabled"] = neg > 0
            if "cutoff_basis" in row and pd.notna(row["cutoff_basis"]):
                defaults["cutoff_basis"] = str(row["cutoff_basis"])
            if "exam_purpose" in row and pd.notna(row["exam_purpose"]) and str(row["exam_purpose"]).strip():
                defaults["exam_purpose"] = str(row["exam_purpose"]).strip()
    defaults["passing_marks"] = round(
        defaults["total_marks"] * defaults["pass_percent"] / 100.0, 2
    )
    return defaults


def get_study_tip(learner_type: str, exam_category: str, margin_marks: float) -> str:
    """Return a concise personalized study tip tailored to learner_type and exam status."""
    base_tips = {
        "Topper": (
            "Focus on full-length timed mock tests, maintain an error log for tricky edge cases, "
            "and use spaced revision cycles to lock in a top percentile score."
        ),
        "Average Student": (
            "Prioritize concept clarity in medium-to-weak chapters, practice previous-year papers "
            "under exam timing, and review mistakes after every test session."
        ),
        "Slow Learner": (
            "Build foundational basics first, split the syllabus into small daily milestones, "
            "use short active-recall flashcards, and stay consistent every day rather than cramming."
        ),
    }
    tip = base_tips.get(learner_type, base_tips["Average Student"])
    if margin_marks < 0:
        extra = (
            " You are currently below the target cutoff — consider increasing daily study hours "
            "or adding more preparation days focusing on high-weightage fundamentals."
        )
    elif exam_category == "Government":
        extra = (
            " Because government exam cutoffs are competitive, keep practicing accuracy to minimize "
            "negative marking penalties."
        )
    else:
        extra = " You are projected above the passing benchmark — keep steady revision to preserve your margin."
    return tip + extra


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the local CSV dataset."""
    return pd.read_csv(dataset_path)


def build_pipeline() -> Pipeline:
    """Build a normalized percentage Ridge regression pipeline with log-scaled total hours."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", LINEAR_NUMERIC_FEATURES),
            ("log_tot", FunctionTransformer(np.log1p, validate=False), LOG_NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )


def train_and_evaluate(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train the normalized percentage model and compute full + holdout metrics."""
    required = set(ALL_MODEL_FEATURES + [TARGET_COL])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    X = data[ALL_MODEL_FEATURES]
    y = data[TARGET_COL].astype(float)

    full_model = build_pipeline()
    full_model.fit(X, y)
    full_preds = full_model.predict(X)

    metrics: dict[str, Any] = {
        "rows": int(len(data)),
        "categories": int(data["exam_category"].nunique()),
        "sub_categories": int(data["exam_sub_category"].nunique()),
        "exam_types": int(data.groupby(["exam_category", "exam_type"]).ngroups)
        if "exam_type" in data.columns
        else 0,
        "learner_types": sorted(data["learner_type"].unique().tolist()),
        "features": list(ALL_MODEL_FEATURES),
        "full_mae_pct": float(mean_absolute_error(y, full_preds)),
        "full_rmse_pct": float(root_mean_squared_error(y, full_preds)),
        "full_r2": float(r2_score(y, full_preds)),
    }

    if len(data) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        split_model = build_pipeline()
        split_model.fit(X_train, y_train)
        test_preds = split_model.predict(X_test)
        metrics.update(
            {
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "test_mae_pct": float(mean_absolute_error(y_test, test_preds)),
                "test_rmse_pct": float(root_mean_squared_error(y_test, test_preds)),
                "test_r2": float(r2_score(y_test, test_preds)),
            }
        )

    return full_model, metrics


def train_and_save_model(
    dataset_path: Path = DATASET_PATH,
    artifact_path: Path = MODEL_ARTIFACT_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train on the CSV dataset and persist model + metrics to a joblib artifact."""
    data = load_dataset(dataset_path)
    model, metrics = train_and_evaluate(data)
    bundle = {"model": model, "metrics": metrics}
    joblib.dump(bundle, artifact_path)
    return model, metrics


def load_model_bundle(
    dataset_path: Path = DATASET_PATH,
    artifact_path: Path = MODEL_ARTIFACT_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the saved model bundle, retraining if missing or outdated schema."""
    if artifact_path.exists():
        bundle = joblib.load(artifact_path)
        saved_features = bundle.get("metrics", {}).get("features")
        if saved_features == ALL_MODEL_FEATURES:
            return bundle["model"], bundle["metrics"]
    return train_and_save_model(dataset_path, artifact_path)


def classify_status(
    exam_category: str,
    predicted_mark: float,
    total_marks: float,
    passing_marks: float,
) -> tuple[str, str]:
    """Return (status_label, tone) comparing prediction against the exam pass/cutoff benchmark."""
    _ = exam_category
    margin_pct = ((predicted_mark - passing_marks) / total_marks * 100.0) if total_marks > 0 else 0.0

    if predicted_mark < passing_marks:
        return "Below Pass / Cutoff Mark", "error"
    if margin_pct < 5.0:
        return "Borderline", "warning"
    return "Qualified / Above Benchmark", "success"


def predict_scaled_mark(
    model: Pipeline,
    *,
    exam_category: str,
    exam_sub_category: str,
    learner_type: str,
    study_days: int,
    daily_study_hours: float,
    total_marks: float,
    passing_marks: float,
    negative_marking_enabled: bool = False,
    negative_marking: float = 0.0,
    estimated_wrong_answers: int = 0,
) -> PredictionResult:
    """Predict normalized %, scale to total_marks, apply optional penalty, and clamp to [0, total_marks]."""
    if not (0 <= study_days <= 365):
        raise ValueError("Number of days studied must be between 0 and 365.")
    if not (0.0 <= daily_study_hours <= 24.0):
        raise ValueError("Daily study hours must be between 0 and 24.")
    if total_marks <= 0:
        raise ValueError("Total marks must be greater than 0.")
    if not (0.0 <= passing_marks <= total_marks):
        raise ValueError("Passing marks must be between 0 and total marks.")
    if negative_marking < 0:
        raise ValueError("Negative marking value cannot be negative.")
    if estimated_wrong_answers < 0:
        raise ValueError("Estimated wrong answers cannot be negative.")

    total_study_hours = round(float(study_days) * float(daily_study_hours), 2)
    input_df = pd.DataFrame(
        [
            {
                "exam_category": exam_category,
                "exam_sub_category": exam_sub_category,
                "learner_type": learner_type,
                "study_days": float(study_days),
                "daily_study_hours": float(daily_study_hours),
                "total_study_hours": total_study_hours,
            }
        ]
    )
    raw_pct = max(0.0, min(100.0, float(model.predict(input_df)[0])))
    raw_mark = max(0.0, min(total_marks, raw_pct / 100.0 * total_marks))

    penalty = (
        float(estimated_wrong_answers) * float(negative_marking)
        if negative_marking_enabled
        else 0.0
    )
    predicted_mark = max(0.0, min(total_marks, raw_mark - penalty))
    predicted_pct = predicted_mark / total_marks * 100.0
    cutoff_pct = passing_marks / total_marks * 100.0
    margin_marks = predicted_mark - passing_marks
    status, tone = classify_status(exam_category, predicted_mark, total_marks, passing_marks)
    tip = get_study_tip(learner_type, exam_category, margin_marks)

    return PredictionResult(
        exam_category=exam_category,
        exam_sub_category=exam_sub_category,
        learner_type=learner_type,
        study_days=int(study_days),
        daily_study_hours=round(float(daily_study_hours), 2),
        total_study_hours=total_study_hours,
        raw_mark=round(raw_mark, 2),
        raw_pct=round(raw_pct, 2),
        penalty=round(penalty, 2),
        predicted_mark=round(predicted_mark, 2),
        predicted_pct=round(predicted_pct, 2),
        passing_marks=round(passing_marks, 2),
        cutoff_pct=round(cutoff_pct, 2),
        total_marks=round(total_marks, 2),
        margin_marks=round(margin_marks, 2),
        status=status,
        tone=tone,
        study_tip=tip,
    )


def build_study_curve(
    model: Pipeline,
    *,
    exam_category: str,
    exam_sub_category: str,
    learner_type: str,
    study_days: int,
    total_marks: float,
    negative_marking_enabled: bool = False,
    negative_marking: float = 0.0,
    estimated_wrong_answers: int = 0,
) -> pd.DataFrame:
    """Compute predicted scaled marks across 0..12 daily study hours for the chosen profile."""
    daily_grid = [h * 0.5 for h in range(25)]
    input_df = pd.DataFrame(
        [
            {
                "exam_category": exam_category,
                "exam_sub_category": exam_sub_category,
                "learner_type": learner_type,
                "study_days": float(study_days),
                "daily_study_hours": h,
                "total_study_hours": round(float(study_days) * h, 2),
            }
            for h in daily_grid
        ]
    )
    raw_pcts = model.predict(input_df)
    penalty = (
        float(estimated_wrong_answers) * float(negative_marking)
        if negative_marking_enabled
        else 0.0
    )
    rows = []
    for h, pct in zip(daily_grid, raw_pcts):
        clamped_pct = max(0.0, min(100.0, float(pct)))
        mark = max(0.0, min(total_marks, clamped_pct / 100.0 * total_marks - penalty))
        rows.append(
            {
                "daily_study_hours": h,
                "total_study_hours": round(float(study_days) * h, 2),
                "predicted_mark": round(mark, 2),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    _, eval_metrics = train_and_save_model()
    print(f"Saved trained model artifact to {MODEL_ARTIFACT_PATH.name}")
    print(
        f"Dataset: {eval_metrics['rows']} rows, "
        f"{eval_metrics['categories']} categories, "
        f"{eval_metrics['sub_categories']} sub-categories, "
        f"{eval_metrics['exam_types']} category-exam pairs"
    )
    print(f"Learner types: {eval_metrics['learner_types']}")
    print(f"Features: {eval_metrics['features']}")
    print(
        f"Full-data fit: MAE={eval_metrics['full_mae_pct']:.2f}%, "
        f"RMSE={eval_metrics['full_rmse_pct']:.2f}%, R2={eval_metrics['full_r2']:.4f}"
    )
    if "test_r2" in eval_metrics:
        print(
            f"Holdout split ({eval_metrics['train_rows']}/{eval_metrics['test_rows']}): "
            f"MAE={eval_metrics['test_mae_pct']:.2f}%, "
            f"RMSE={eval_metrics['test_rmse_pct']:.2f}%, R2={eval_metrics['test_r2']:.4f}"
        )
