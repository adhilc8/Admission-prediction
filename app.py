import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request, send_file

from keam_ml import DATA, FEATURES, MODEL_PATH, load_clean_data

app = Flask(__name__)
df = load_clean_data()

# ML model (trained by train_model.py). The app still works without it.
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
metrics_file = Path(__file__).parent / "model_metrics.json"
model_info = json.loads(metrics_file.read_text()) if metrics_file.exists() else None

ALL_COURSES = "All engineering courses"


def page_context(**extra):
    return dict(
        courses=[ALL_COURSES] + sorted(df.course.unique()),
        categories=sorted(df.category.unique()),
        model_ready=model is not None,
        **extra,
    )


def estimate_missing(view, category, rank):
    """Use the ML model to estimate closing ranks for course + college pairs
    that have no published rank in the chosen category."""
    pairs = view[["course", "college_code", "college_name", "college_type"]].drop_duplicates(["course", "college_code"])
    published = view[view.category == category][["course", "college_code"]]
    missing = pairs.merge(published, on=["course", "college_code"], how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"].drop(columns="_merge").copy()
    if missing.empty:
        return []
    missing["category"] = category
    missing["closing_rank"] = model.predict(missing[FEATURES]).round().clip(min=1)
    missing = missing[rank <= missing.closing_rank].copy()
    missing["status"] = "ML estimate (within)"
    missing["estimated"] = True
    return missing.sort_values(["course", "closing_rank"]).to_dict("records")


@app.get("/")
def home():
    return render_template(
        "index.html",
        results=None,
        form={"rank": "10000", "category": "SM", "course": ALL_COURSES, "college": "", "near": False, "estimate": False},
        **page_context(),
    )


@app.post("/")
def predict():
    form = {
        "rank": request.form.get("rank", "").strip(),
        "category": request.form.get("category", "SM"),
        "course": request.form.get("course", ALL_COURSES),
        "college": request.form.get("college", "").strip(),
        "near": request.form.get("near") == "on",
        "estimate": request.form.get("estimate") == "on",
    }
    try:
        rank = int(form["rank"])
        if rank < 1:
            raise ValueError
    except ValueError:
        return render_template("index.html", results=[], error="Enter a valid rank greater than zero.", form=form, **page_context())

    view = df.copy()
    if form["course"] != ALL_COURSES:
        view = view[view.course == form["course"]]
    if form["college"]:
        view = view[view.college_name.str.contains(form["college"], case=False, na=False)]

    published = view[view.category == form["category"]].copy()
    published["status"] = published.closing_rank.apply(
        lambda cutoff: "Within 2025 cutoff" if rank <= cutoff else
        ("Close to cutoff" if form["near"] and rank <= cutoff * 1.1 else "Beyond 2025 cutoff")
    )
    published["estimated"] = False
    results = published[published.status != "Beyond 2025 cutoff"].sort_values(["course", "closing_rank"]).to_dict("records")

    if form["estimate"] and model is not None:
        results += estimate_missing(view, form["category"], rank)

    return render_template("index.html", results=results, form=form, **page_context())


@app.get("/download")
def download():
    return send_file(DATA, as_attachment=True, download_name="keam_2025_cutoffs.csv", mimetype="text/csv")


if __name__ == "__main__":
    app.run(debug=True)
