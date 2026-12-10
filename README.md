# KEAM College Admission Predictor

A Flask website that helps students explore engineering colleges using KEAM cutoff data. The app fits a scikit-learn Random Forest regression model to estimate closing ranks for a course, college, and category.

## Dataset

`keam_2025_cutoffs.csv` contains 5,010 category-level cutoff records from CEE Kerala's KEAM 2025 Engineering First Phase Allotment – Last Rank Table (Final), dated 21 July 2025. It covers 51 courses and 139 colleges. The source PDF is included in this folder.

Dataset columns: year, allotment_phase, course, college_code, college_name, college_type, category, closing_rank.

## Machine-learning approach

At startup, the app trains a `RandomForestRegressor` on the included cutoff rows. It one-hot encodes course, college code, college type, category, and allotment phase, and uses year as a numeric feature. For each matching option, the app displays both the published 2025 closing rank and the model-estimated cutoff rank. The student's rank is compared with the model estimate to build the shortlist.

The repository has only one year of cutoff data. This is enough to demonstrate fitting and using an ML model, but it cannot establish how well the model predicts future-year cutoffs. The estimates are educational only; the app does not estimate admission probability. Add multiple years of official cutoff data and evaluate on a held-out year before relying on future-year forecasts.

## Run in VS Code on Windows

1. Open this folder in VS Code. Confirm `app.py`, `keam_2025_cutoffs.csv`, and `requirements.txt` are in the same folder.
2. Choose **Terminal → New Terminal**.
3. If the terminal is not already in this folder, run:

   `cd "C:\\Users\\adhil\\OneDrive\\Desktop\\projects\\mini project"`

4. Install dependencies:

   `python -m pip install -r requirements.txt`

5. Start the website:

   `python app.py`

6. Open `http://127.0.0.1:5000`. Keep the terminal running while you use it. Press Ctrl+C to stop it.

If `python` is not recognized, use `py` instead.

## Data interpretation

A smaller KEAM rank is better. “Within ML estimate” means the entered rank is numerically less than or equal to the estimated cutoff. “Near ML estimate” is the optional 10% exploration range. Published 2025 cutoffs are shown beside estimates for transparency. Actual allotments depend on current-year ranks, options submitted, seats, reservation rules, and allotment phase.
