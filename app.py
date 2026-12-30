"""Streamlit web application for categorized Exam Mark Prediction (CSV-only)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from model import (
    DATASET_PATH,
    ESTIMATED_CUTOFF,
    FIXED_QUALIFYING,
    LEARNER_TYPES,
    MODEL_ARTIFACT_PATH,
    build_study_curve,
    find_sub_category,
    get_categories,
    get_exam_defaults_from_df,
    get_exam_types,
    get_sub_categories,
    load_dataset,
    load_model_bundle,
    predict_scaled_mark,
)

st.set_page_config(
    page_title="Exam Mark Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_dataset_cached(mtime: float) -> pd.DataFrame:
    _ = mtime
    return load_dataset()


@st.cache_resource(show_spinner=False)
def get_model_cached(model_mtime: float):
    _ = model_mtime
    return load_model_bundle()


def _sync_exam_defaults(dataset_df: pd.DataFrame, exam_category: str, exam_type: str) -> dict:
    """Pull defaults directly from the CSV dataset whenever the selected exam changes."""
    defaults = get_exam_defaults_from_df(dataset_df, exam_category, exam_type)
    selection_key = f"{exam_category}::{exam_type}"
    if st.session_state.get("last_selection") != selection_key:
        st.session_state["last_selection"] = selection_key
        st.session_state["total_marks_input"] = float(defaults["total_marks"])
        st.session_state["pass_percent_input"] = float(defaults["pass_percent"])
        st.session_state["neg_enabled_input"] = bool(defaults["neg_enabled"])
        st.session_state["neg_value_input"] = float(defaults["negative_marking"])
        st.session_state["est_wrong_input"] = 0
        st.session_state["study_days_input"] = int(defaults["default_days"])
        st.session_state["daily_hours_input"] = float(defaults["default_daily_hours"])
    return defaults


def _format_mark(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:.2f}"


def _format_gap(margin_marks: float) -> str:
    if margin_marks > 0:
        return f"+{margin_marks:.2f} above"
    if margin_marks < 0:
        return f"{margin_marks:.2f} below"
    return "0.00 (on cutoff)"


def _render_status_banner(
    tone: str,
    status: str,
    margin_marks: float,
    total_marks: float,
    cutoff_basis: str,
) -> None:
    pct_margin = (margin_marks / total_marks * 100.0) if total_marks > 0 else 0.0
    sign = "+" if margin_marks >= 0 else ""
    msg = (
        f"**Status: {status}** — Gap: **{_format_gap(margin_marks)}** "
        f"({sign}{pct_margin:.1f}% vs. {cutoff_basis})"
    )
    if tone == "success":
        st.success(msg, icon="✅")
    elif tone == "warning":
        st.warning(msg, icon="⚠️")
    else:
        st.error(msg, icon="📉")


def _build_comparison_chart(result) -> alt.Chart:
    bars = [
        {"Metric": "Auto Pass / Cutoff", "Marks": result.passing_marks, "Color": "#f59e0b"},
    ]
    if result.penalty > 0:
        bars.append({"Metric": "Raw Predicted", "Marks": result.raw_mark, "Color": "#60a5fa"})
        bars.append({"Metric": "Adjusted Predicted", "Marks": result.predicted_mark, "Color": "#2563eb"})
    else:
        bars.append({"Metric": "Predicted Mark", "Marks": result.predicted_mark, "Color": "#2563eb"})
    bars.append({"Metric": "Total Marks", "Marks": result.total_marks, "Color": "#94a3b8"})

    chart_df = pd.DataFrame(bars)
    order = [b["Metric"] for b in bars]

    bar = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
        .encode(
            x=alt.X("Metric:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "Marks:Q",
                scale=alt.Scale(domain=[0, max(result.total_marks, 1.0)]),
                title="Marks",
            ),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Metric:N", alt.Tooltip("Marks:Q", format=".2f")],
        )
    )
    labels = bar.mark_text(dy=-8, fontWeight="bold").encode(
        text=alt.Text("Marks:Q", format=".2f"),
        color=alt.value("#1e293b"),
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [result.passing_marks]}))
        .mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2)
        .encode(y="y:Q")
    )
    return (bar + labels + rule).properties(
        height=300,
        title="Predicted Mark vs. Pass / Cutoff & Total Marks",
    )


def _build_curve_chart(
    curve_df: pd.DataFrame,
    learner_type: str,
    study_days: int,
    current_daily_hours: float,
    current_mark: float,
    passing_marks: float,
    total_marks: float,
) -> alt.Chart:
    max_x = max(12.0, float(current_daily_hours))
    line = (
        alt.Chart(curve_df)
        .mark_line(color="#2563eb", strokeWidth=2.5)
        .encode(
            x=alt.X(
                "daily_study_hours:Q",
                title=f"Daily Study Hours (over {study_days} days)",
                scale=alt.Scale(domain=[0, max_x]),
            ),
            y=alt.Y(
                "predicted_mark:Q",
                title="Predicted Mark",
                scale=alt.Scale(domain=[0, max(total_marks, 1.0)]),
            ),
            tooltip=[
                alt.Tooltip("daily_study_hours:Q", title="Daily Hours", format=".1f"),
                alt.Tooltip("total_study_hours:Q", title="Total Hours", format=".1f"),
                alt.Tooltip("predicted_mark:Q", title="Predicted Mark", format=".2f"),
            ],
        )
    )
    cutoff_rule = (
        alt.Chart(pd.DataFrame({"y": [passing_marks]}))
        .mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2)
        .encode(y="y:Q")
    )
    point = (
        alt.Chart(
            pd.DataFrame(
                [
                    {
                        "daily_study_hours": current_daily_hours,
                        "total_study_hours": round(study_days * current_daily_hours, 2),
                        "predicted_mark": current_mark,
                    }
                ]
            )
        )
        .mark_circle(color="#dc2626", size=140)
        .encode(
            x="daily_study_hours:Q",
            y="predicted_mark:Q",
            tooltip=[
                alt.Tooltip("daily_study_hours:Q", title="Your Daily Hours", format=".1f"),
                alt.Tooltip("total_study_hours:Q", title="Your Total Hours", format=".1f"),
                alt.Tooltip("predicted_mark:Q", title="Your Prediction", format=".2f"),
            ],
        )
    )
    return (line + cutoff_rule + point).properties(
        height=300,
        title=f"Predicted Mark vs. Daily Hours ({learner_type}, {study_days} Days)",
    )


def main() -> None:
    dataset_mtime = DATASET_PATH.stat().st_mtime if DATASET_PATH.exists() else 0.0
    model_mtime = MODEL_ARTIFACT_PATH.stat().st_mtime if MODEL_ARTIFACT_PATH.exists() else 0.0

    dataset_df = get_dataset_cached(dataset_mtime)
    model, metrics = get_model_cached(model_mtime)

    st.title("🎓 Exam Mark Predictor")
    st.caption(
        "Predict marks across **School**, **College**, **107 Indian Government Exams**, "
        "and **Private** exams with automatic CSV-backed pass/cutoff benchmarks, custom total marks, "
        "learner profiles, and study-effort modeling."
    )

    # ---- Sidebar Inputs ----
    with st.sidebar:
        st.header("Student & Exam Setup")

        learner_type = st.selectbox(
            "Student / Learner Type",
            LEARNER_TYPES,
            index=1,
            key="learner_type_select",
        )

        categories = get_categories()
        exam_category = st.selectbox("Exam Category", categories, key="exam_category_select")

        if exam_category == "Government":
            sub_categories = ["All"] + get_sub_categories("Government")
            selected_sub_filter = st.selectbox(
                "Government Exam Sub-Category",
                sub_categories,
                key="gov_sub_category_filter",
            )
            exam_types = get_exam_types("Government", selected_sub_filter)
            exam_type = st.selectbox(
                f"Exam Type ({len(exam_types)} available — type to search)",
                exam_types,
                key="exam_type_select",
            )
        else:
            exam_types = get_exam_types(exam_category)
            exam_type = st.selectbox(
                f"Exam Type ({len(exam_types)} available)",
                exam_types,
                key="exam_type_select",
            )

        exam_sub_category = find_sub_category(exam_category, exam_type)
        defaults = _sync_exam_defaults(dataset_df, exam_category, exam_type)
        cutoff_basis = defaults["cutoff_basis"]
        cutoff_note = defaults.get("cutoff_note", "")

        total_marks = st.number_input(
            "Total Marks (editable)",
            min_value=1.0,
            max_value=10000.0,
            step=1.0,
            key="total_marks_input",
        )

        # Auto-calculated passing marks scaled proportionally whenever total_marks changes
        pass_percent = st.slider(
            "Pass / Cutoff (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="pass_percent_input",
        )
        passing_marks = round(total_marks * pass_percent / 100.0, 2)
        basis_tag = "📌 Fixed Minimum Qualifying" if cutoff_basis == FIXED_QUALIFYING else "📊 Estimated Typical Cutoff (UR)"
        st.info(
            f"**{basis_tag}**\n\n"
            f"Auto-set Pass / Cutoff: **{passing_marks:.2f} / {_format_mark(total_marks)} ({pass_percent:.1f}%)**"
            + (f"\n\n_{cutoff_note}_" if cutoff_note else "")
        )

        st.divider()
        st.subheader("Study Effort")
        study_days = int(
            st.number_input(
                "Number of Days Studied",
                min_value=0,
                max_value=365,
                step=1,
                key="study_days_input",
            )
        )
        daily_study_hours = float(
            st.slider(
                "Study Hours per Day",
                min_value=0.0,
                max_value=16.0,
                step=0.5,
                key="daily_hours_input",
            )
        )
        total_study_hours = round(study_days * daily_study_hours, 2)
        st.caption(
            f"**Total Study Hours:** {total_study_hours:.1f} hrs "
            f"({study_days} days × {daily_study_hours:.1f} hrs/day)"
        )

        st.divider()
        st.subheader("Negative Marking")
        neg_enabled = st.checkbox("Enable negative marking", key="neg_enabled_input")
        if neg_enabled:
            neg_value = st.number_input(
                "Penalty per wrong answer (marks)",
                min_value=0.0,
                max_value=float(total_marks),
                step=0.01,
                format="%.2f",
                key="neg_value_input",
            )
            est_wrong = st.number_input(
                "Estimated wrong answers",
                min_value=0,
                max_value=1000,
                step=1,
                key="est_wrong_input",
            )
        else:
            neg_value = 0.0
            est_wrong = 0

    # ---- Compute Prediction ----
    result = predict_scaled_mark(
        model,
        exam_category=exam_category,
        exam_sub_category=exam_sub_category,
        learner_type=learner_type,
        study_days=study_days,
        daily_study_hours=daily_study_hours,
        total_marks=total_marks,
        passing_marks=passing_marks,
        negative_marking_enabled=neg_enabled,
        negative_marking=neg_value,
        estimated_wrong_answers=int(est_wrong),
    )

    tab_predict, tab_csv = st.tabs(["🎯 Predictor", "📄 CSV Dataset"])

    # ---- Tab 1: Predictor ----
    with tab_predict:
        subtitle = (
            f"{exam_category} › {exam_sub_category} › {exam_type}"
            if exam_category == "Government"
            else f"{exam_category} — {exam_type}"
        )
        st.subheader(subtitle)
        _render_status_banner(result.tone, result.status, result.margin_marks, result.total_marks, cutoff_basis)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Predicted Mark",
            f"{result.predicted_mark:.2f} / {_format_mark(result.total_marks)}",
            delta=f"{result.predicted_pct:.1f}%",
            delta_color="off",
        )
        col2.metric(
            "Auto Pass / Cutoff",
            f"{result.passing_marks:.2f} / {_format_mark(result.total_marks)}",
            delta=f"{result.cutoff_pct:.1f}%",
            delta_color="off",
        )
        col3.metric(
            "Gap vs. Benchmark",
            _format_gap(result.margin_marks),
            delta=f"{result.margin_marks:+.2f} marks",
        )
        if result.penalty > 0:
            col4.metric(
                "Negative Penalty",
                f"-{result.penalty:.2f}",
                delta=f"Raw: {result.raw_mark:.2f}",
                delta_color="off",
            )
        else:
            col4.metric(
                "Total Study Effort",
                f"{result.total_study_hours:.1f} hrs",
                delta=f"{result.study_days}d × {result.daily_study_hours:.1f}h",
                delta_color="off",
            )

        st.markdown(
            f"**Student Profile & Effort Summary:** `{result.learner_type}` · "
            f"{result.study_days} days × {result.daily_study_hours:.1f} hrs/day = "
            f"**{result.total_study_hours:.1f} total study hours** · "
            f"Benchmark Type: **{cutoff_basis}**"
        )
        if cutoff_basis == ESTIMATED_CUTOFF:
            st.caption(
                "Note: Official competitive exam cutoffs vary yearly by reservation category, "
                "difficulty, and post. The auto-filled value is a typical General/UR benchmark."
            )
        st.info(f"**Personalized Study Tip ({result.learner_type}):** {result.study_tip}", icon="💡")

        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.altair_chart(_build_comparison_chart(result), width="stretch")
        with chart_right:
            curve_df = build_study_curve(
                model,
                exam_category=exam_category,
                exam_sub_category=exam_sub_category,
                learner_type=learner_type,
                study_days=study_days,
                total_marks=total_marks,
                negative_marking_enabled=neg_enabled,
                negative_marking=neg_value,
                estimated_wrong_answers=int(est_wrong),
            )
            st.altair_chart(
                _build_curve_chart(
                    curve_df,
                    learner_type,
                    study_days,
                    daily_study_hours,
                    result.predicted_mark,
                    result.passing_marks,
                    result.total_marks,
                ),
                width="stretch",
            )

        # ---- Government Exam Purpose Panel (directly below the prediction graph) ----
        if exam_category == "Government":
            exam_purpose = defaults.get("exam_purpose", "").strip()
            if exam_purpose:
                st.info(
                    f"### 🏛️ About {exam_type} — Purpose\n\n"
                    f"**Sub-Category:** `{exam_sub_category}`\n\n"
                    f"{exam_purpose}",
                )

        with st.expander("Model & Evaluation Details"):
            st.markdown(
                f"Trained strictly on `{DATASET_PATH.name}` and loaded from `{MODEL_ARTIFACT_PATH.name}`. "
                "Uses **Ridge Regression** with `OneHotEncoder(handle_unknown='ignore')` on "
                "`exam_category`, `exam_sub_category`, and `learner_type`, plus `study_days`, "
                "`daily_study_hours`, and `log1p(total_study_hours)` to predict normalized percentage "
                "(`mark_pct`), scaled to your custom `total_marks` and clamped to `[0, total_marks]`."
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Training Rows", metrics["rows"])
            if "test_r2" in metrics:
                m2.metric("Holdout R² (80/20)", f"{metrics['test_r2']:.4f}")
                m3.metric("Holdout MAE (%)", f"{metrics['test_mae_pct']:.2f}")
                m4.metric("Holdout RMSE (%)", f"{metrics['test_rmse_pct']:.2f}")
            else:
                m2.metric("Full-Data R²", f"{metrics['full_r2']:.4f}")
                m3.metric("Full-Data MAE (%)", f"{metrics['full_mae_pct']:.2f}")
                m4.metric("Full-Data RMSE (%)", f"{metrics['full_rmse_pct']:.2f}")
            st.caption(
                f"Full-data fit: R² = {metrics['full_r2']:.4f}, MAE = {metrics['full_mae_pct']:.2f}%, "
                f"RMSE = {metrics['full_rmse_pct']:.2f}% across {metrics['categories']} categories, "
                f"{metrics['sub_categories']} sub-categories, and {metrics['exam_types']} exam types."
            )

    # ---- Tab 2: Read-only CSV Dataset Browser ----
    with tab_csv:
        st.subheader("CSV Dataset Explorer (`2.Dataset.txt`)")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Rows", len(dataset_df))
        d2.metric("Government Exams", int(dataset_df[dataset_df["exam_category"] == "Government"]["exam_type"].nunique()))
        d3.metric("Category–Type Pairs", int(dataset_df.groupby(["exam_category", "exam_type"]).ngroups))
        d4.metric("Avg Score (%)", f"{dataset_df['mark_pct'].mean():.1f}%")

        search_query = st.text_input(
            "Search exam name / sub-category",
            placeholder="e.g., TNPSC, IBPS, GATE, UPSC, SSC, RRB, Agniveer...",
            key="csv_search_input",
        )
        f1, f2, f3, f4 = st.columns(4)
        cat_filter = f1.selectbox("Category", ["All"] + get_categories(), key="csv_cat_filter")
        sub_options = (
            get_sub_categories(cat_filter)
            if cat_filter != "All"
            else sorted(dataset_df["exam_sub_category"].unique().tolist())
        )
        sub_filter = f2.selectbox("Sub-Category", ["All"] + sub_options, key="csv_sub_filter")
        learner_filter = f3.selectbox("Learner Type", ["All"] + LEARNER_TYPES, key="csv_learner_filter")
        basis_filter = f4.selectbox(
            "Cutoff Basis",
            ["All", FIXED_QUALIFYING, ESTIMATED_CUTOFF],
            key="csv_basis_filter",
        )

        filtered = dataset_df.copy()
        if cat_filter != "All":
            filtered = filtered[filtered["exam_category"] == cat_filter]
        if sub_filter != "All":
            filtered = filtered[filtered["exam_sub_category"] == sub_filter]
        if learner_filter != "All":
            filtered = filtered[filtered["learner_type"] == learner_filter]
        if basis_filter != "All":
            filtered = filtered[filtered["cutoff_basis"] == basis_filter]
        if search_query.strip():
            q = search_query.strip().lower()
            mask = (
                filtered["exam_type"].str.lower().str.contains(q, regex=False)
                | filtered["exam_sub_category"].str.lower().str.contains(q, regex=False)
                | filtered["exam_category"].str.lower().str.contains(q, regex=False)
            )
            filtered = filtered[mask]

        st.caption(f"Showing **{len(filtered)}** of {len(dataset_df)} rows.")
        st.dataframe(filtered, width="stretch", hide_index=True)

        st.download_button(
            "⬇️ Download Filtered Dataset (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="mark_prediction_dataset.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
