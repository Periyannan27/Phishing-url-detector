# Phishing URL Detection System

A hybrid web-based cybersecurity tool built with **Python**, **Scikit-learn**, and **Streamlit** that analyzes URLs and classifies them as **Legitimate**, **Suspicious**, or **Phishing**. It combines lexical URL feature extraction, a Random Forest machine-learning classifier, and rule-based explanations to highlight *why* a URL was flagged.

## Live Demo
- **Deployed App:** `https://<your-app-name>.streamlit.app` *(Replace with your Streamlit Community Cloud link)*

---

## Features
- **Live URL Analysis:** Paste any URL to receive a verdict (`LEGITIMATE`, `SUSPICIOUS`, or `PHISHING`), risk probability score, and visual progress bar.
- **Explainable Output:** Lists specific suspicious characteristics detected in the URL (e.g., raw IP address, missing HTTPS, risky TLD, URL shortener, suspicious keywords).
- **16 Extracted Lexical Features:** Inspect the exact feature values extracted from any submitted URL.
- **Model Evaluation Dashboard:** Displays Accuracy, Precision, Recall, F1-Score, Classification Report, and a Confusion Matrix heatmap.
- **15 Test URLs Benchmark:** Built-in table comparing expected vs. actual verdicts across legitimate and phishing sample URLs.

---

## Extracted URL Features (16 Features)
| Feature | Description |
|---|---|
| `url_length` | Total character length of the URL |
| `hostname_length` | Length of the domain/hostname |
| `path_length` | Length of the URL path |
| `num_dots` | Number of `.` characters in the URL |
| `num_hyphens` | Number of `-` characters in the URL |
| `num_at` | Number of `@` symbols (often used to mask destinations) |
| `num_digits` | Count of numeric digits in the URL |
| `special_char_count` | Count of `@`, `-`, `_`, `=`, `&`, `%`, `?`, `~` |
| `subdomain_count` | Number of subdomains before the root domain |
| `has_ip` | `1` if the hostname is a raw IPv4 address, else `0` |
| `uses_https` | `1` if the URL starts with `https://`, else `0` |
| `keyword_hits` | Count of suspicious phishing keywords (e.g., `login`, `verify`, `banking`, `urgent`) |
| `has_risky_tld` | `1` if the TLD is in a commonly abused list (e.g., `.tk`, `.ml`, `.xyz`, `.top`) |
| `is_shortened` | `1` if the domain matches a known URL shortener (e.g., `bit.ly`, `tinyurl.com`) |
| `double_slash_redirect` | `1` if extra `//` appears in the URL path |
| `hostname_entropy` | Shannon entropy of the hostname to detect randomly generated strings |

---

## Dataset & Model Methodology
- **Starter Dataset:** 80 labelled URLs (`0` = Legitimate, `1` = Phishing) generated inside `app.py` with realistic URL variations.
- **Algorithm:** `RandomForestClassifier` (`n_estimators=150`, `random_state=42`).
- **Train/Test Split:** 75% training / 25% testing with stratified sampling.
- **Hybrid Verdict Logic:**
  - `PHISHING`: Predicted phishing with probability ≥ 70%
  - `SUSPICIOUS`: Predicted phishing, probability ≥ 40%, or 2+ rule-based warning signals
  - `LEGITIMATE`: Otherwise

---

## Tech Stack
- **Language:** Python 3.10+
- **Web UI:** Streamlit
- **Machine Learning:** Scikit-learn, Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

---

## Project Structure
```text
phishing-url-detector/
├── app.py              # Complete application (features, ML model, UI, benchmark)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
