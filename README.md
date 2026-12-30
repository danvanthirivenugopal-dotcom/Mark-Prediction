# Exam Mark Predictor

A **Streamlit** web application that predicts exam marks across **School**, **College**, **107 major Indian Government exams**, and **Private** exams using custom `total_marks`, `learner_type` (`Topper`, `Average Student`, `Slow Learner`), `study_days`, `daily_study_hours`, and derived `total_study_hours`. Runs strictly on the local CSV dataset (`2.Dataset.txt`) and saved **scikit-learn** artifact (`mark_model.joblib`) — **no SQLite or external database required**.

## Covered Exam Categories (124 Total)

- **School (8):** Class Test, Monthly Test, Unit Test, Internal Assessment, Quarterly, Half-Yearly, Board Exam (10th), Board Exam (12th)
- **College (5):** Internal Assessment, Assignment/Seminar, Lab/Practical, Model Exam, Semester Exam
- **Government (107 across 11 sub-categories):**
  - **UPSC (10):** Civil Services (IAS/IPS/IFS), Engineering Services (ESE/IES), Indian Forest Service (IFoS), CDS, NDA/NA, CAPF (AC), Combined Medical Services (CMS), IES/ISS, Combined Geo-Scientist, EPFO (EO/AO/APFC)
  - **SSC (10):** CGL, CHSL, MTS, GD Constable, JE, CPO (SI), Stenographer (Grade C & D), JHT, Selection Post, Scientific Assistant
  - **Banking & Finance (13):** IBPS PO, IBPS Clerk, IBPS SO, IBPS RRB (Officer & Assistant), SBI PO, SBI Clerk, SBI SO, RBI Grade B, RBI Assistant, NABARD Grade A/B, SIDBI Grade A, NHB Officer, Cooperative Bank Exams
  - **Insurance (8):** LIC AAO, LIC ADO, LIC Assistant, NIACL AO, NIACL Assistant, OICL AO, UIIC AO, GIC Officer
  - **Railways (7):** RRB NTPC, RRB Group D, RRB ALP, RRB JE, RPF Constable, RPF SI, Metro Rail Exams
  - **Defence & Paramilitary (8):** AFCAT, Indian Navy (INET / SSR / MR / SSC Officer), Indian Army Agniveer (GD/Tech/Clerk), Indian Air Force Agniveer Vayu (X & Y), Indian Coast Guard (Navik/Yantrik), Territorial Army, JAG, MNS
  - **Engineering, Research & PSUs (14):** GATE, ISRO Scientist/Engineer, DRDO Scientist, BARC, NIELIT/NIC, NTPC, IOCL, ONGC, BHEL, BEL, PGCIL, Coal India, GAIL, FCI
  - **TNPSC & TN State (8):** TNPSC Group 1, TNPSC Group 2 & 2A, TNPSC Group 4 & VAO, TNPSC Group 3, TNUSRB (SI & Police Constable), TRB (PG/BT/Assistant), TANCET, TNEB/TANGEDCO
  - **Other State PSCs & Boards (18):** UPPSC, BPSC, MPSC, GPSC, KPSC (Karnataka), KPSC (Kerala), APPSC, TSPSC, WBPSC, RPSC, MPPSC, HPSC, JKPSC, OPSC, PPSC, DSSSB, State Engineering Services (SES), State Police SI/Constable
  - **Teaching & Academic (7):** CTET, State TET (TNTET, etc.), UGC-NET, CSIR-NET, KVS, NVS, EMRS
  - **Judiciary & Law / Other (4):** State Judicial Services, CLAT PG (Govt/PSU), CBI Recruitment, IB ACIO
- **Private (4):** Placement Tests, Coding/Aptitude Assessments, Company-specific Exams, Certifications

## Project Structure

- `app.py` — Streamlit web app (Predictor with learner profile, searchable Government exams, auto pass/cutoff marks, Government Exam Purpose card below the graph, study-effort inputs, personalized tips, Altair charts, and searchable CSV Dataset explorer & download)
- `model.py` — Complete 124-exam catalog, CSV loader, training/evaluation script, saved artifact loader, prediction/scaling helpers, and personalized study tips
- `exam_purposes.py` — Accurate 1–2 sentence purpose descriptions for all 124 exams (107 Government + School/College/Private)
- `2.Dataset.txt` — Updated CSV dataset (608 rows, 16 columns: `exam_category`, `exam_sub_category`, `exam_type`, `exam_purpose`, `learner_type`, `total_marks`, `passing_marks`, `pass_percent`, `cutoff_basis`, `negative_marking`, `study_days`, `daily_study_hours`, `total_study_hours`, `study_hours`, `mark`, `mark_pct`)
- `mark_model.joblib` — Trained Ridge regression pipeline + metrics bundle
- `requirements.txt` — Python dependencies for local runs and Streamlit Community Cloud
- `1.Mark_Prediction.py` — Legacy Tkinter GUI & CLI predictor (`--evaluate`, `--hours`)
- `3.Requirments.txt` — Original human-readable notes file (kept as-is)
- `4.Screenshot.png` — Screenshot of the legacy Tkinter GUI

## Setup & How to Open Locally

```powershell
cd D:\Mark_Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python model.py
streamlit run app.py
```

> If `streamlit` is not on `PATH` on Windows, run `python -m streamlit run app.py`. If port `8501` is busy, run `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502` and open `http://127.0.0.1:8502`.

### Legacy Tkinter GUI / CLI

```powershell
python 1.Mark_Prediction.py                  # Tkinter GUI
python 1.Mark_Prediction.py --evaluate       # Headless evaluation metrics
python 1.Mark_Prediction.py --hours 6.5      # Single CLI prediction
```

## Deploy to Streamlit Community Cloud

1. Push changes to `https://github.com/danvanthirivenugopal-dotcom/Mark-Prediction` (`main` branch).
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** and select:
   - **Repository:** `danvanthirivenugopal-dotcom/Mark-Prediction`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. Streamlit Community Cloud installs `requirements.txt` and runs cleanly on Linux using relative paths.
