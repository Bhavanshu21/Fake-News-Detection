import streamlit as st
import requests

API_URL = "http://127.0.0.1:5000/predict"

# -----------------------------------------------------------
# PAGE SETTINGS
# -----------------------------------------------------------
st.set_page_config(
    page_title="Credibility Checker",
    page_icon="🔍",
    layout="centered"
)

# -----------------------------------------------------------
# CUSTOM CSS (Elegant Modern Look)
# -----------------------------------------------------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.title {
    font-size: 48px;
    font-weight: bold;
    color: #1f4e79;
    text-align: center;
    margin-bottom: -10px;
}
.subtitle {
    font-size: 20px;
    text-align: center;
    color: #3a3a3a;
    margin-bottom: 25px;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    margin-top: 20px;
}
.result-title {
    font-size: 24px;
    font-weight: 700;
}
.confidence-bar {
    height: 12px;
    background-color: #e8e8e8;
    border-radius: 6px;
    margin-top: 8px;
}
.filled {
    height: 12px;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------
st.sidebar.title("🔍 Credibility Checker")
st.sidebar.markdown("A formal AI tool to analyze news credibility.")

# -----------------------------------------------------------
# MAIN TITLES
# -----------------------------------------------------------
st.markdown("<div class='title'>Credibility Checker</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered Fake News & Claim Analysis</div>", unsafe_allow_html=True)

# -----------------------------------------------------------
# INPUT TEXT
# -----------------------------------------------------------
user_text = st.text_area("Paste the news article or claim below:", height=230)

# -----------------------------------------------------------
# BUTTON
# -----------------------------------------------------------
if st.button("Analyze Credibility"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")
    
    else:
        with st.spinner("Analyzing credibility..."):

            try:
                response = requests.post(API_URL, json={"text": user_text})
                data = response.json()

                if "error" in data:
                    st.error(data["error"])
                else:
                    label = data["label"]
                    confidence = round(data["confidence"]*100, 2)
                    score = data["credibility_score"]

                    # Risk styling
                    if score <= 30:
                        bg = "#ffebe8"
                        bar = "red"
                        risk = "🔴 HIGH RISK"
                    elif score <= 65:
                        bg = "#fff3cd"
                        bar = "orange"
                        risk = "🟠 MEDIUM RISK"
                    else:
                        bg = "#e6ffec"
                        bar = "green"
                        risk = "🟢 LOW RISK"

                    # -----------------------------------------------------------
                    # RESULT CARD (FIXED — NO RAW HTML)
                    # -----------------------------------------------------------
                    html_result = f"""
<div class='card' style='background-color:{bg};'>
    <div class='result-title'>Analysis Result</div>
    <p><b>Final Verdict:</b> {label}</p>
    <p><b>Credibility Score:</b> {score}%</p>
    <p><b>Risk Level:</b> {risk}</p>
    <p><b>Model Confidence:</b> {confidence}%</p>
</div>
"""
                    st.markdown(html_result, unsafe_allow_html=True)

                    # -----------------------------------------------------------
                    # IMPROVED INSIGHTS
                    # -----------------------------------------------------------
                    st.markdown("### 🧠 Intelligence Insights")

                    # Claim type analysis
                    if "petrol" in user_text.lower():
                        st.info("**Claim Type:** Economic / Fuel Policy")
                    elif "pm" in user_text.lower() or "government" in user_text.lower():
                        st.info("**Claim Type:** Political Claim")
                    else:
                        st.info("**Claim Type:** General Statement")

                    # Suspicious claims
                    danger_claims = ["free petrol","free gas","free electricity","miracle","100% guarantee"]
                    detected = [c for c in danger_claims if c in user_text.lower()]
                    if detected:
                        st.warning(f"⚠ Suspicious claim detected: {', '.join(detected)}")
                    else:
                        st.success("✔ No suspicious claim patterns found.")

                    # Writing complexity
                    avg_len = sum(len(w) for w in user_text.split())/(len(user_text.split())+1)
                    if avg_len > 6:
                        st.info("**Writing Style:** Complex / Hard to read")
                    else:
                        st.info("**Writing Style:** Simple / Easy to read")

                    # Sensationalism
                    sens_words = ["shocking","breaking","unbelievable","exposed","viral"]
                    sens_level = sum(1 for w in sens_words if w in user_text.lower())
                    if sens_level > 2:
                        st.warning("**Sensationalism Level:** HIGH 🔴")
                    else:
                        st.success("**Sensationalism Level:** LOW 🟢")

            except:
                st.error("Could not connect to backend!")
