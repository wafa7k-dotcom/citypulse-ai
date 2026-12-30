# CityPulse AI MVP Baseline

This package contains the first baseline version of the CityPulse AI text-classification model.

## Dataset
- Total records: 1234
- Train: 863
- Validation: 185
- Test: 186
- Categories: Public Facility, Roads, Streetlight, Traffic, Waste, Water Leak

## Model
- TF-IDF character n-grams
- Logistic Regression with balanced class weights
- Test accuracy: 0.9892
- Macro F1: 0.8150

## Important limitation
The high accuracy should not be treated as production-level evidence. Many augmented reports use repeated templates, and some categories have very few records, especially Water Leak.

## Files
- `CityPulse_MVP_Cleaned_Dataset.csv`
- `CityPulse_MVP_Dataset_and_Results.xlsx`
- `citypulse_category_model.joblib`
- `model_metadata.json`
- `model_evaluation.txt`
- `train_model.py`
- `predict.py`

## Run prediction
```bash
pip install -r requirements.txt
python predict.py
```

## Run the API
`main.py` is a FastAPI service that classifies a report and saves it to MySQL. `index.html` is a small demo page that calls it.

```bash
pip install -r requirements-api.txt
uvicorn main:app --reload
```

Before running, set your own values in `DB_CONFIG` in `main.py` and create a `reports` table with the columns
`id` (auto increment), `report_text`, `category`, `priority` and `confidence`.
