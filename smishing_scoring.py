"""Scoring functions for the smishing susceptibility survey (Microsoft Forms export)."""
import pandas as pd

KEY = {1: "احتيالية", 2: "آمنة", 3: "احتيالية", 4: "آمنة", 5: "آمنة",
       6: "احتيالية", 7: "احتيالية", 8: "آمنة", 9: "آمنة", 10: "احتيالية"}
SCALE = {"أبدًا": 1, "نادرًا": 2, "أحيانًا": 3, "غالبًا": 4, "دائمًا": 5}
BEHAVIOR = ["q33", "q34", "q35", "q37", "q38"]
REVERSED = ["q35", "q37"]          # risky behaviours: new score = 6 - score

def apply_attention_check(df):
    """Keep only respondents who chose 'Sometimes' (أحيانًا) in Q36."""
    return df[df["q36"] == "أحيانًا"].copy()

def accuracy(df):
    """One point per correct classification; 'Not sure' scores zero (0-10)."""
    return sum((df[f"m{m}"] == ans).astype(int) for m, ans in KEY.items())

def behavior_score(df):
    items = df[BEHAVIOR].replace(SCALE).astype(int)
    items[REVERSED] = 6 - items[REVERSED]
    return items.mean(axis=1)

def calibration(df, acc):
    conf = df[[f"c{m}" for m in KEY]].astype(float).mean(axis=1)
    gap = (conf - 1) / 4 * 100 - acc * 10
    group = pd.cut(gap, [-999, -20, 20, 999],
                   labels=["Underconfident", "Calibrated", "Overconfident"])
    return gap, group

def score(df):
    df = apply_attention_check(df)
    df["accuracy"] = accuracy(df)
    df["behavior"] = behavior_score(df)
    df["gap"], df["confidence_group"] = calibration(df, df["accuracy"])
    return df
