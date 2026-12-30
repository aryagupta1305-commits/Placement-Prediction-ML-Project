# Student Placement Prediction

A supervised machine learning project that predicts student placement outcomes (`PlacementStatus`: `Placed` vs. `NotPlaced`) using academic scores, training indicators, and skill ratings, paired with an exported XGBoost classifier and a multi-page Streamlit application.

## Overview
- **Goal:** Estimate placement likelihood so students can track readiness and colleges/placement cells can target training support.
- **Dataset:** `placementdata.csv` — 10,000 student records × 12 columns (`StudentID`, `CGPA`, `Internships`, `Projects`, `Workshops/Certifications`, `AptitudeTestScore`, `SoftSkillsRating`, `ExtracurricularActivities`, `PlacementTraining`, `SSC_Marks`, `HSC_Marks`, and `PlacementStatus`).
- **Data Quality & Distribution:** 0 missing values, 0 duplicate rows, 5,803 `NotPlaced` (58.03%) vs. 4,197 `Placed` (41.97%); mean `CGPA` 7.70 (6.5–9.1), mean `AptitudeTestScore` 79.45 (60–90), mean `SoftSkillsRating` 4.32 (3.0–4.8).
- **Workflow:** Exploratory analysis, skewness checks, VIF multicollinearity checks, model experimentation (`LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `XGBClassifier`, `SVC`), hyperparameter search (`GridSearchCV` / `RandomizedSearchCV`), tree export (`DT_Model.png`), and a saved binary `XGBClassifier` model (300 trees, `max_depth=7`, `learning_rate=0.1`).

## Repository Contents
- `Placement_data_EDA_Prediction - Logistic regression_KNN_DT_RF_Boosting_SVC_HT_2.ipynb` — End-to-end EDA, statistical checks, and classification workflow.
- `placementdata.csv` — Student placement dataset (10,000 rows).
- `Placement_EDA_XGB_2.pkl` — Serialized binary `XGBClassifier` model artifact (10 input features).
- `app.py` — Streamlit application (`Home`, `Prediction`, `About`) with `@st.cache_resource` model loading and form-gated inference.
- `assets/placement_banner.png` — Single local banner image rendered on `Home` when present.
- `Untitled_3.ipynb` — Scratch notebook used to write `app.py`.
- `requirements.txt` — Python dependencies required to run the notebooks and app.
- `.gitignore` — Excludes local caches, checkpoints, virtual environments, and OS files.

## Streamlit App (`app.py`)
- Loads `Placement_EDA_XGB_2.pkl` once per session using `@st.cache_resource` and reads `assets/placement_banner.png` via a relative `Path` check so missing visuals never crash the app.
- Uses a sidebar router (`Home`, `Prediction`, `About`) and collects all 10 features (`CGPA`, `Internships`, `Projects`, `Workshops/Certifications`, `AptitudeTestScore`, `SoftSkillsRating`, `ExtracurricularActivities`, `PlacementTraining`, `SSC_Marks`, `HSC_Marks`) inside `st.form`, gating inference on `submit`.
- Run locally with `streamlit run app.py` after confirming `model.feature_names_in_` matches your encoded DataFrame columns.

## Requirements to Run This Repository
- **Python:** 3.10+ (Anaconda / Windows, macOS, or Linux)
- **Core Packages (`requirements.txt`):**
  - `streamlit`
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `xgboost`
  - `statsmodels`
  - `matplotlib`
  - `seaborn`
  - `networkx`[cite: 85]

## Installation & Setup
1. Clone or download the repository and open a terminal in the project root
   ```bash
   git clone [https://github.com/aryagupta1305-commits/](https://github.com/aryagupta1305-commits/)<your-repo-name>.git 
   cd <your-repo-name>
2. Install the required dependencies
   ````bash
   pip install -r requirements.txt
3. Run the Streamlit app
   ````bash
   streamlit run app.py
4. (Optional)L Open the EDA notebook in Jupyter Notebook to review preprocessing, encoding, and model comparison steps
   git clone [https://github.com/aryagupta1305-commits/](https://github.com/aryagupta1305-commits/)<your-repo-name>.git
   cd <your-repo-name>
