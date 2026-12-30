# Exam Mark Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dan-mark-prediction.streamlit.app/)

## Live Demo

**[https://dan-mark-prediction.streamlit.app/](https://dan-mark-prediction.streamlit.app/)**

An interactive **Streamlit** web application that predicts exam marks across **School**, **College**, **107 major Indian Government exams**, and **Private** exams. Powered by a **scikit-learn** Ridge regression pipeline trained on a local CSV dataset (`2.Dataset.txt`)—no SQLite or external database required.

---

## Features

- **124 Covered Exams:**
  - **School (8):** Class Test, Monthly Test, Unit Test, Internal Assessment, Quarterly, Half-Yearly, Board Exam (10th), Board Exam (12th)
  - **College (5):** Internal Assessment, Assignment/Seminar, Lab/Practical, Model Exam, Semester Exam
  - **Government (107 across 11 sub-categories):** UPSC (10), SSC (10), Banking & Finance (13), Insurance (8), Railways (7), Defence & Paramilitary (8), Engineering, Research & PSUs (14), TNPSC & TN State (8), Other State PSCs & Boards (18), Teaching & Academic (7), Judiciary & Law / Other (4)
  - **Private (4):** Placement Tests, Coding/Aptitude Assessments, Company-specific Exams, Certifications
- **Dynamic Marks & Auto Pass/Cutoff Benchmarks:** Custom `total_marks` input with automatic default pass/qualifying marks, negative marking, and General/UR cutoff benchmarks for government exams.
- **Government Exam Purpose Card:** Displays a concise 1–2 sentence purpose summary (conducting body, roles, or career path) directly below the prediction graph.
- **Study Effort & Learner Profile:** Factors in `learner_type` (`Topper`, `Average Student`, `Slow Learner`), `study_days`, `daily_study_hours`, and derived `total_study_hours`, along with personalized study tips.
- **Interactive Charts & Dataset Explorer:** Visualizes predicted marks against total and pass/cutoff marks using Altair, plus a searchable CSV explorer with download support.

---

## Project Structure

- `app.py` — Streamlit web application
- `model.py` — Exam catalog, CSV loader, Ridge regression training, and scaling helpers
- `exam_purposes.py` — Purpose descriptions for all 124 exams
- `2.Dataset.txt` — CSV dataset (608 rows, 16 columns)
- `mark_model.joblib` — Saved trained model artifact
- `requirements.txt` — Python dependencies
- `1.Mark_Prediction.py` — Legacy Tkinter GUI & CLI predictor
- `3.Requirments.txt` — Original notes file
- `4.Screenshot.png` — Legacy GUI screenshot

---

## Run Locally

```powershell
git clone [https://github.com/danvanthirivenugopal-dotcom/Mark-Prediction.git](https://github.com/danvanthirivenugopal-dotcom/Mark-Prediction.git)
cd Mark-Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python model.py
streamlit run app.py
