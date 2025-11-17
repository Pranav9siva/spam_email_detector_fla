#Load saved model and do real-time prediction

import pickle
from typing import Dict, Any
import os
from app.automata import compile_patterns, automata_matches, extract_features_from_texts
import pandas as pd


def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    model = obj.get('model') if isinstance(obj, dict) else obj
    patterns = obj.get('patterns') if isinstance(obj, dict) else None
    compiled = compile_patterns(patterns) if patterns is not None else compile_patterns()
    return model, compiled

def real_time_detect(text: str, model, compiled_patterns) -> Dict[str, Any]:
    t = str(text)
    matched = automata_matches(t, compiled_patterns=compiled_patterns)
    # build features
    rows = extract_features_from_texts([t], compiled_patterns=compiled_patterns)
    df = pd.DataFrame(rows)
    pred = int(model.predict(df)[0])
    prob = None
    try:
        prob = float(model.predict_proba(df)[:, 1][0])
    except Exception:
        prob = None
    return {
        'prediction': pred,
        'prob_spam': prob,
        'matched_rules': matched,
        'input': text
    }