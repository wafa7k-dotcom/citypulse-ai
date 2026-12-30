# CityPulse AI MVP - Baseline Training
import csv
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

DATASET = "CityPulse_MVP_Cleaned_Dataset.csv"
MODEL_OUT = "citypulse_category_model.joblib"

def normalize_ar(text: str) -> str:
    text = text or ""
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه")
    text = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

rows = []
with open(DATASET, encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

texts = [normalize_ar(row["text"]) for row in rows]
labels = [row["category"] for row in rows]

x_train, x_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.15, random_state=42, stratify=labels
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5),
        min_df=2, max_features=30000, sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    )),
])

model.fit(x_train, y_train)
predictions = model.predict(x_test)
print(classification_report(y_test, predictions, zero_division=0))
joblib.dump(model, MODEL_OUT)
print(f"Saved model to {MODEL_OUT}")
