# KEAM College Admission Predictor

A Flask website that compares a student's KEAM rank with official engineering course, college, and category closing ranks.

## Dataset

`keam_2025_cutoffs.csv` contains 5,010 category-level cutoff records parsed from CEE Kerala's KEAM 2025 Engineering First Phase Allotment – Last Rank Table (Final), dated 21 July 2025. It covers 51 courses and 139 colleges. The source PDF is included in this folder.

Dataset columns: year, allotment_phase, course, college_code, college_name, college_type, category, closing_rank.

## Run in VS Code on Windows

1. Open this folder in VS Code. Confirm `app.py`, `keam_2025_cutoffs.csv`, and `requirements.txt` are in the same folder.
2. Choose **Terminal → New Terminal**.
3. If the terminal is not already in this folder, run:

   `cd "C:\Users\adhil\OneDrive\Desktop\projects\mini project"`

4. Install dependencies:

   `python -m pip install -r requirements.txt`

5. Start the website:

   `python app.py`

6. Open `http://127.0.0.1:5000` in your browser. Keep the terminal running while you use the website. Press Ctrl+C in the terminal to stop it.

If `python` is not recognized, use `py` instead.

## Prediction method and limitations

The site has two parts:

1. **Cutoff comparison (default).** It compares the student's rank with the published 2025 closing rank for the selected category and shows a match when `student_rank <= closing_rank`. This uses official data only.
2. **ML estimate (optional checkbox).** For course and college pairs with no published rank in the chosen category, a trained regression model estimates the closing rank. These rows are marked "ML estimate" and shown with a `~` in front of the rank.

The dataset has closing ranks only, not individual admitted or rejected students, so there is no labelled data for a classifier. The model therefore solves a regression task: given course, college, college type and category, predict the closing rank.

## ML model

Run `python train_model.py` to retrain. It cleans the data, compares three models and saves the best one to `keam_model.joblib` (metrics are written to `model_metrics.json`).

- **Features:** course, college code, college type (G/S/N), reservation category (one-hot encoded)
- **Target:** closing rank
- **Models compared:** mean-rank baseline, Ridge Regression, Random Forest (scikit-learn)
- **Saved model:** the one with the lowest error on the stricter test, refit on all 5,010 records

| Model | Random 80/20 split (MAE / R2) | Unseen course + college pairs (MAE / R2) |
|---|---|---|
| Baseline (mean rank) | 16,873 / 0.00 | 17,385 / -0.01 |
| Ridge Regression | 6,600 / 0.81 | 6,902 / 0.81 |
| Random Forest | 6,025 / 0.80 | 7,466 / 0.73 |

Ridge Regression is saved because it has the lowest error on unseen course + college pairs and a tiny model file (Random Forest is about 137 MB).

**Limits:** only one allotment phase of one year is available, so the model cannot forecast future years, and an average error of about 6,900 ranks is large for top ranks. Estimates are a rough guide, not official cutoffs. Future cutoffs can change with seat availability, preferences, rank distribution, policy, and allotment phase.

Category codes follow the CEE table (SM, EZ, MU, LA, DV, VK, BH, BX, KN, KU, SC, ST, EW, and FW where printed). Rows with no published rank are omitted from the official data.
