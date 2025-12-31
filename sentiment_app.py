import streamlit as st
import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)

# ---------------- TITLE ----------------
st.title("💬 Sentiment Analysis Web App")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Settings & Help")

    language = st.selectbox(
        "🌍 Select Language",
        ["English", "Multilingual"],
        help="Choose multilingual for non-English text"
    )

    st.markdown("---")

    st.markdown("""
    ### 📂 Supported File
    - CSV files only
    - Must contain a column with text (comments, reviews, feedback)

    ### 🧠 Sentiment Logic
    - **Positive** → Confident positive opinion  
    - **Negative** → Confident negative opinion  
    - **Neutral** → Low-confidence or mixed sentiment

    ### ⚙️ Tips
    - Adjust **Neutral Threshold** to control strictness
    - Larger files take more time
    - Everything runs locally — no data is stored
    """)

# ---------------- DESCRIPTION ----------------
st.markdown("""
### 📘 How to Use
1. Upload a CSV file  
2. Select the text column  
3. Customize labels & settings  
4. Click **Analyze Sentiment**  
5. Search, filter & download results  
""")

st.divider()

# ---------------- MODEL LOADER ----------------
@st.cache_resource(show_spinner=True)
def load_model(lang):
    if lang == "Multilingual":
        return pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-xlm-roberta-base-sentiment"
        )
    else:
        return pipeline(
            "sentiment-analysis",
            model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        )

classifier = load_model(language)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📤 Upload CSV file",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    text_column = st.selectbox(
        "📝 Select text column",
        df.columns
    )

    # ---------------- CUSTOM LABELS ----------------
    st.subheader("🏷️ Custom Sentiment Labels")

    col1, col2, col3 = st.columns(3)
    with col1:
        positive_label = st.text_input("Positive label", "Positive 😊")
    with col2:
        neutral_label = st.text_input("Neutral label", "Neutral 😐")
    with col3:
        negative_label = st.text_input("Negative label", "Negative 😠")

    # ---------------- SETTINGS ----------------
    neutral_threshold = st.slider(
        "⚖️ Neutral confidence threshold",
        0.5, 0.9, 0.65, 0.05,
        help="Below this confidence → Neutral"
    )

    batch_size = st.number_input(
        "⚡ Batch size",
        min_value=1,
        max_value=64,
        value=16,
        help="Higher batch = faster but more memory"
    )

    st.divider()

    # ---------------- ANALYSIS ----------------
    if st.button("🚀 Analyze Sentiment"):
        comments = df[text_column].astype(str).tolist()

        sentiments = []
        scores = []

        progress = st.progress(0.0)

        for i in range(0, len(comments), batch_size):
            batch = comments[i:i + batch_size]
            results = classifier(batch)

            for r in results:
                label = r["label"].lower()
                score = r["score"]

                if score < neutral_threshold:
                    sentiments.append(neutral_label)
                elif "pos" in label:
                    sentiments.append(positive_label)
                else:
                    sentiments.append(negative_label)

                scores.append(round(score, 4))

            progress.progress(min((i + batch_size) / len(comments), 1.0))

        df["sentiment"] = sentiments
        df["confidence_score"] = scores

        st.success("✅ Sentiment analysis completed")

        # ---------------- SEARCH & FILTER ----------------
        st.subheader("🔎 Search & Filter Results")

        search_text = st.text_input(
            "Search comments",
            help="Type a keyword and press Enter"
        ).strip().lower()

        sentiment_filter = st.multiselect(
            "Filter by sentiment",
            options=df["sentiment"].unique(),
            default=list(df["sentiment"].unique())
        )

        # ---- SAFE FILTER LOGIC ----
        filtered_df = df.copy()

        if search_text:
            filtered_df = filtered_df[
                filtered_df[text_column]
                .astype(str)
                .str.lower()
                .str.contains(search_text, na=False)
            ]

        filtered_df = filtered_df[
            filtered_df["sentiment"].isin(sentiment_filter)
        ]

        st.write(f"🔢 Showing **{len(filtered_df)}** results")
        st.dataframe(filtered_df, use_container_width=True)

        # ---------------- PIE CHART ----------------
        st.subheader("📊 Sentiment Distribution")

        sentiment_counts = filtered_df["sentiment"].value_counts()

        fig, ax = plt.subplots()
        ax.pie(
            sentiment_counts,
            labels=sentiment_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")

        st.pyplot(fig)

        # ---------------- DOWNLOAD ----------------
        csv = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Results",
            data=csv,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv"
        )
