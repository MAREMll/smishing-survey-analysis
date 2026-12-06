# Smishing Susceptibility Survey – Analysis Code

Code for the Master's project *Evaluating University Students' Susceptibility to
Arabic-Language SMS Phishing (Smishing) Attacks* (University of Bisha).

**Data note:** ethical approval for real data collection was not granted within the
project timeline. As directed by the course supervisor, the analysis was run on
1,000 synthetic responses generated from the survey questions. The same scripts can be
applied to the real Microsoft Forms export once data collection is approved.

## Files

| File | Purpose |
|---|---|
| `generate_synthetic_data.py` | Creates the 1,000 synthetic responses (`data/synthetic_responses.csv`, fixed seed). |
| `smishing_scoring.py` | Scoring rules: attention check, accuracy (0–10), behaviour score with reversed items, confidence groups. |
| `analysis.py` | Prints every statistic reported in Chapter 5 (descriptives, t-tests, ANOVA, chi-square, correlations, regression). |
| `make_figures.py` | Draws Figures 5.1–5.4. |
| `test_scoring.py` | Test cases TC-03 to TC-10 (Table 5.1). |

## Run

```
pip install pandas numpy scipy matplotlib
python generate_synthetic_data.py
python test_scoring.py
python analysis.py data/synthetic_responses.csv
python make_figures.py
```

## Column names

Messages `m1`–`m10` (آمنة / احتيالية / غير متأكد), confidence `c1`–`c10` (1–5),
behaviour `q33`–`q38` (أبدًا … دائمًا), attention item `q36`, past victimization `q39`,
general confidence `q11`, and the background columns used in `analysis.py`.
