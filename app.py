from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, send_file
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

app = Flask(__name__)
DATA = Path(__file__).parent / "keam_2025_cutoffs.csv"
df = pd.read_csv(DATA)
df["closing_rank"] = pd.to_numeric(df["closing_rank"], errors="coerce")
df = df.dropna(subset=["closing_rank"]).copy()

# Educational regression model fitted to the included historical cutoff table.
FEATURES = ["course", "college_code", "college_type", "category", "year", "allotment_phase"]
CATEGORICAL = ["course", "college_code", "college_type", "category", "allotment_phase"]
preprocessor = ColumnTransformer(
    [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
    remainder="passthrough",
)
model = Pipeline([
    ("features", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
    )),
])
model.fit(df[FEATURES], df["closing_rank"])

COURSES = ["All engineering courses"] + sorted(df.course.unique())
CATEGORIES = sorted(df.category.unique())
DEFAULT_FORM = {
    "rank": "10000",
    "category": "SM",
    "course": "All engineering courses",
    "college": "",
    "near": False,
}


def render_page(**kwargs):
    return render_template("index.html", courses=COURSES, categories=CATEGORIES, **kwargs)


@app.get("/")
def home():
    return render_page(results=None, form=DEFAULT_FORM, error=None)


@app.post("/")
def predict():
    form = {
        "rank": request.form.get("rank", "").strip(),
        "category": request.form.get("category", "SM"),
        "course": request.form.get("course", "All engineering courses"),
        "college": request.form.get("college", "").strip(),
        "near": request.form.get("near") == "on",
    }
    try:
        rank = int(form["rank"])
        if rank < 1:
            raise ValueError
    except ValueError:
        return render_page(results=[], error="Enter a valid rank greater than zero.", form=form)

    view = df.copy()
    if form["course"] != "All engineering courses":
        view = view[view.course == form["course"]]
    if form["college"]:
        view = view[view.college_name.str.contains(form["college"], case=False, na=False)]
    view = view[view.category == form["category"]].copy()

    if view.empty:
        return render_page(results=[], error=None, form=form)

    view["predicted_cutoff"] = model.predict(view[FEATURES]).round().astype(int)
    view["status"] = view["predicted_cutoff"].apply(
        lambda cutoff: "Within ML estimate" if rank <= cutoff else
        ("Near ML estimate" if form["near"] and rank <= cutoff * 1.1 else "Beyond ML estimate")
    )
    results = view[view.status != "Beyond ML estimate"].sort_values(
        ["course", "predicted_cutoff"], ascending=[True, False]
    ).to_dict("records")
    return render_page(results=results, error=None, form=form)


@app.get("/download")
def download():
    return send_file(
        DATA,
        as_attachment=True,
        download_name="keam_2025_cutoffs.csv",
        mimetype="text/csv",
    )


if __name__ == "__main__":
    app.run(debug=True)
