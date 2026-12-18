import re
import math
from urllib.parse import urlparse
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# =========================================================
# 1. PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Phishing URL Detection System",
    page_icon="🛡️",
    layout="wide",
)

# =========================================================
# 2. FEATURE EXTRACTION & RULE-BASED EXPLANATION
# =========================================================
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "verification", "account", "update",
    "secure", "banking", "paypal", "ebay", "amazon", "apple", "microsoft",
    "netflix", "confirm", "password", "credential", "wallet", "suspend",
    "limited", "urgent", "free", "bonus", "gift", "support", "helpdesk"
]

URL_SHORTENERS = [
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly"
]

RISKY_TLDS = {".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".click", ".buzz"}


def shannon_entropy(text: str) -> float:
    """Calculates Shannon entropy to detect randomly generated domains."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_features(url: str) -> dict:
    """Extract 16 lexical & structural URL features."""
    url = url.strip()
    parse_url = url if url.startswith(("http://", "https://")) else "http://" + url
    parsed = urlparse(parse_url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""

    has_ip = 1 if re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", hostname) else 0
    host_parts = [p for p in hostname.split(".") if p]
    subdomain_count = 0 if (has_ip or len(host_parts) <= 2) else len(host_parts) - 2

    lower_url = url.lower()
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)
    tld = f".{host_parts[-1]}" if len(host_parts) >= 2 else ""
    has_risky_tld = 1 if tld in RISKY_TLDS else 0
    is_shortened = 1 if any(s in hostname for s in URL_SHORTENERS) else 0
    uses_https = 1 if url.lower().startswith("https://") else 0
    special_chars = sum(url.count(ch) for ch in ["@", "-", "_", "=", "&", "%", "?", "~"])

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_at": url.count("@"),
        "num_digits": sum(c.isdigit() for c in url),
        "special_char_count": special_chars,
        "subdomain_count": subdomain_count,
        "has_ip": has_ip,
        "uses_https": uses_https,
        "keyword_hits": keyword_hits,
        "has_risky_tld": has_risky_tld,
        "is_shortened": is_shortened,
        "double_slash_redirect": 1 if url.find("//", 8) != -1 else 0,
        "hostname_entropy": round(shannon_entropy(hostname), 3),
    }


def explain_features(features: dict) -> list[str]:
    """Human-readable reasons explaining why a URL was flagged."""
    reasons = []
    if features["has_ip"] == 1:
        reasons.append("Uses a raw IP address instead of a domain name.")
    if features["uses_https"] == 0:
        reasons.append("Does not use HTTPS encryption.")
    if features["url_length"] > 75:
        reasons.append(f"Unusually long URL ({features['url_length']} characters).")
    if features["num_at"] > 0:
        reasons.append("Contains '@' symbol (often used to mask the real destination).")
    if features["double_slash_redirect"] == 1:
        reasons.append("Contains extra '//' in the path (potential redirect trick).")
    if features["subdomain_count"] >= 2:
        reasons.append(f"Multiple subdomains detected ({features['subdomain_count']}).")
    if features["num_dots"] >= 4:
        reasons.append(f"High number of dots ({features['num_dots']}).")
    if features["num_hyphens"] >= 2:
        reasons.append(f"Multiple hyphens ({features['num_hyphens']}), common in spoofed domains.")
    if features["keyword_hits"] >= 1:
        reasons.append(f"Contains {features['keyword_hits']} suspicious phishing keyword(s).")
    if features["has_risky_tld"] == 1:
        reasons.append("Uses a high-risk / frequently abused top-level domain (TLD).")
    if features["is_shortened"] == 1:
        reasons.append("Uses a URL shortening service hiding the true target.")
    if features["hostname_entropy"] > 3.8:
        reasons.append(f"High domain entropy ({features['hostname_entropy']}), suggesting random generation.")
    return reasons


# =========================================================
# 3. DATASET & MODEL TRAINING (CACHED FOR SPEED)
# =========================================================
@st.cache_resource
def train_and_evaluate():
    legit_urls = [
        "https://www.google.com/search?q=cybersecurity",
        "https://github.com/torvalds/linux",
        "https://www.wikipedia.org/wiki/Phishing",
        "https://www.amazon.in/dp/B09G9FPHY6",
        "https://www.microsoft.com/en-in/security",
        "https://www.python.org/downloads/",
        "https://stackoverflow.com/questions/tagged/python",
        "https://www.linkedin.com/jobs/",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.hdfcbank.com/personal/ways-to-bank",
        "https://www.sbi.co.in/web/personal-banking",
        "https://docs.streamlit.io/develop/api-reference",
        "https://www.cloudflare.com/learning/ddos/",
        "https://www.bbc.com/news/technology",
        "https://www.coursera.org/learn/cyber-security",
        "https://www.reddit.com/r/netsec/",
        "https://www.apple.com/in/iphone/",
        "https://www.mozilla.org/en-US/firefox/",
        "https://www.nist.gov/cyberframework",
        "https://www.paypal.com/in/home",
    ]
    phish_urls = [
        "http://192.168.1.45/paypal-login/verify-account.php",
        "http://secure-login-update-banking.tk/confirm?user=admin",
        "https://paypal.com.account-verify-security.xyz/signin",
        "http://apple-support-verify@evil-domain.ml/password-reset",
        "http://bit.ly/3xY9zFakeBankLogin",
        "https://netflix-billing-update-urgent.top/login/verify",
        "http://amazon-free-gift-card-claim.gq/bonus?id=99281",
        "http://microsoft.security.alert.helpdesk.cf/credential//update",
        "http://login-ebay-suspended-account-confirm.buzz/index.html",
        "http://203.0.113.10/secure/bank/update_info.php",
        "https://www.hdfc-bank-kyc-update-alert.xyz/verify",
        "http://signin.google.com.verify-user-session.click/auth",
        "http://wallet-connect-airdrop-bonus-claim.tk/login",
        "https://secure-paypal-verification-2026.zip/account",
        "http://tinyurl.com/urgent-password-reset-now",
        "http://update-bank-credentials-immediately.ga/login.php",
        "https://facebook-security-check-login.top/confirm-identity",
        "http://45.33.32.156/admin/wp-login-verify.php",
        "http://sbi-yono-kyc-suspend-alert.ml/update-pan",
        "http://chase-banking-secure-verify.xyz//redirect/login",
    ]

    rows = []
    for u in legit_urls:
        rows.append({"url": u, "label": 0})
        rows.append({"url": u + "?ref=home", "label": 0})
    for u in phish_urls:
        rows.append({"url": u, "label": 1})
        rows.append({"url": u + "&session=84920", "label": 1})

    df = pd.DataFrame(rows)
    X = pd.DataFrame([extract_features(u) for u in df["url"]])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(
            y_test, y_pred, target_names=["Legitimate", "Phishing"]
        ),
        "dataset_size": len(df),
    }
    return model, metrics


def predict_url(model, url: str):
    feats = extract_features(url)
    reasons = explain_features(feats)
    X_in = pd.DataFrame([feats])
    pred = model.predict(X_in)[0]
    prob = model.predict_proba(X_in)[0][1]

    if pred == 1 and prob >= 0.70:
        verdict = "PHISHING"
    elif pred == 1 or prob >= 0.40 or len(reasons) >= 2:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LEGITIMATE"

    return verdict, prob, reasons, feats


model, metrics = train_and_evaluate()

# =========================================================
# 4. STREAMLIT WEB UI (AbuseIPDB Style)
# =========================================================
st.title("🛡️ Phishing URL Detection System")
st.caption(
    "Hybrid URL Threat Scanner combining Lexical Feature Extraction, Rule-Based Explanations, and Random Forest ML."
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Analyze URL",
    "📊 Model Evaluation",
    "🧪 15 Test URLs Benchmark",
])

# --- TAB 1: LIVE URL CHECKER ---
with tab1:
    st.subheader("Check a URL")
    url_input = st.text_input(
        "Paste any URL to analyze:",
        placeholder="e.g., https://paypal.com.account-verify-security.xyz/signin",
    )

    if st.button("Analyze URL", type="primary") and url_input.strip():
        verdict, prob, reasons, feats = predict_url(model, url_input)

        col1, col2 = st.columns(2)
        with col1:
            if verdict == "PHISHING":
                st.error(f"### Verdict: **{verdict}** (Risk: {prob*100:.1f}%)")
            elif verdict == "SUSPICIOUS":
                st.warning(f"### Verdict: **{verdict}** (Risk: {prob*100:.1f}%)")
            else:
                st.success(f"### Verdict: **{verdict}** (Risk: {prob*100:.1f}%)")

        with col2:
            st.metric("Phishing Probability", f"{prob*100:.1f}%")
            st.progress(float(prob))

        st.subheader("Reasons / Contributing Signals")
        if reasons:
            for r in reasons:
                st.markdown(f"- ⚠️ {r}")
        else:
            st.markdown("- ✅ No obvious suspicious URL patterns detected.")

        st.subheader("Extracted Feature Values")
        st.dataframe(
            pd.DataFrame([feats]).T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

# --- TAB 2: MODEL EVALUATION ---
with tab2:
    st.subheader("Random Forest Model Performance")
    st.info(f"Trained & evaluated on {metrics['dataset_size']} labelled URLs (75% Train / 25% Test split).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    c4.metric("F1-Score", f"{metrics['f1_score']*100:.1f}%")

    col_cm, col_rep = st.columns([1, 1])
    with col_cm:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            metrics["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col_rep:
        st.markdown("**Classification Report**")
        st.code(metrics["report"])

# --- TAB 3: 15 TEST URLS ---
with tab3:
    st.subheader("15 Sample Test URLs (Expected vs Actual)")
    test_urls = [
        ("https://www.google.com", "Legitimate"),
        ("https://github.com/explore", "Legitimate"),
        ("https://www.wikipedia.org/wiki/SOC", "Legitimate"),
        ("https://www.amazon.in/dp/B09G9FPHY6", "Legitimate"),
        ("https://www.microsoft.com/en-in/security", "Legitimate"),
        ("https://www.hdfcbank.com/personal", "Legitimate"),
        ("https://www.python.org/downloads/", "Legitimate"),
        ("http://192.168.1.45/paypal-login/verify.php", "Phishing"),
        ("https://paypal.com.account-verify.xyz/signin", "Phishing"),
        ("http://apple-support@evil-domain.ml/reset", "Phishing"),
        ("http://bit.ly/3xY9zFakeBankLogin", "Suspicious/Phishing"),
        ("https://netflix-billing-update-urgent.top/login", "Phishing"),
        ("http://amazon-free-gift-card.gq/bonus", "Phishing"),
        ("http://203.0.113.10/secure//bank/update.php", "Phishing"),
        ("http://login-ebay-suspended-account.buzz/", "Phishing"),
    ]

    results = []
    for u, expected in test_urls:
        v, p, rs, _ = predict_url(model, u)
        results.append({
            "URL": u,
            "Expected": expected,
            "Actual": v,
            "Risk (%)": round(p * 100, 1),
            "Reasons": "; ".join(rs) if rs else "Clean URL",
        })

    st.dataframe(pd.DataFrame(results), use_container_width=True)
