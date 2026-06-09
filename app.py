import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("virality_model.pkl")

# ---------------- UI SETUP ----------------
st.set_page_config(page_title="Virality AI", layout="centered")

st.title("🔥 Social Media Virality Predictor")
st.markdown("Paste your post and get AI prediction of virality 🚀")

st.divider()

# ---------------- USER INPUTS ----------------
caption = st.text_area("📝 Enter your post caption")

hashtags = st.text_input("🏷️ Hashtags (comma separated)")

col1, col2 = st.columns(2)

with col1:
    platform = st.selectbox("📱 Platform", ["Instagram", "Twitter", "YouTube", "LinkedIn"])

with col2:
    topic = st.selectbox(
        "📌 Topic",
        [
            "Technology", "Sports", "Entertainment", "Education",
            "Politics", "Business", "Health", "Memes",
            "Lifestyle", "Science", "Travel", "Gaming"
        ]
    )

st.divider()

# ---------------- FEATURE ENGINEERING ----------------

# Sentiment (simple rule-based fallback)
positive_words = ["good", "great", "love", "amazing", "best", "awesome", "happy"]
negative_words = ["bad", "hate", "worst", "angry", "sad", "stupid", "boring"]

text = caption.lower()

sentiment_score = (
    sum(word in text for word in positive_words)
    - sum(word in text for word in negative_words)
)

# Toxicity (auto computed, NOT user input)
toxic_words = ["hate", "stupid", "idiot", "worst", "kill", "angry"]

toxicity_score = sum(word in text for word in toxic_words) / max(len(text.split()), 1)

# Hashtag count
hashtag_count = len([h for h in hashtags.split(",") if h.strip() != ""])

# ---------------- ENCODING ----------------
platform_map = {
    "Instagram": 0,
    "Twitter": 1,
    "YouTube": 2,
    "LinkedIn": 3
}

topic_map = {
    "Technology": 0,
    "Sports": 1,
    "Entertainment": 2,
    "Education": 3,
    "Politics": 4,
    "Business": 5,
    "Health": 6,
    "Memes": 7,
    "Lifestyle": 8,
    "Science": 9,
    "Travel": 10,
    "Gaming": 11
}

# ---------------- INPUT VECTOR ----------------
input_data = np.array([[
    sentiment_score,
    toxicity_score,
    hashtag_count,
    platform_map[platform],
    topic_map[topic]
]])

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Virality"):

    prob = model.predict_proba(input_data)[0][1]
    pred = model.predict(input_data)[0]

    st.subheader("📊 Results")

    st.metric("🔥 Virality Score", f"{prob*100:.2f}%")

    # UI feedback
    if prob > 0.75:
        st.success("🚀 HIGH VIRALITY POST")
        st.balloons()
    elif prob > 0.45:
        st.warning("⚠️ MODERATE VIRALITY")
    else:
        st.error("📉 LOW VIRALITY")

    st.divider()

    st.write("Prediction:", "Viral 🚀" if pred == 1 else "Not Viral 📉")

    st.caption("AI model analyzes sentiment, toxicity, hashtags and topic to estimate virality")