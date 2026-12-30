import re
import joblib

MODEL_PATH = "citypulse_category_model.joblib"

PRIORITY_RULES = {
    "Water Leak": "High",
    "Traffic": "High",
    "Roads": "Medium",
    "Streetlight": "Medium",
    "Waste": "Medium",
    "Public Facility": "Low",
}

def normalize_ar(text: str) -> str:
    text = text or ""
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه")
    text = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

model = joblib.load(MODEL_PATH)
report_text = input("اكتب البلاغ: ").strip()
category = model.predict([normalize_ar(report_text)])[0]
priority = PRIORITY_RULES.get(category, "Medium")

print({"category": category, "priority": priority})
