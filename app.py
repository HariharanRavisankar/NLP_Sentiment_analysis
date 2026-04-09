import pandas as pd
import numpy as np
import re
import nltk
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st
from wordcloud import WordCloud

# --- DATA LOADING ---
nltk.download('stopwords')
nltk.download('wordnet')

st.set_page_config(page_title="Al Echo Sentiment Dashboard", layout="wide")

def load_data():
    base_path = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_path, 'Data', 'chatgpt_style_reviews_dataset.xlsx - Sheet1.csv')
    
    if not os.path.exists(file_path):
        st.error(f"File not found at: {file_path}")
        st.stop()
        
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df

df = load_data()

# --- PREPROCESSING ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    tokens = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(tokens)

df['cleaned_review'] = df['review'].apply(clean_text)
df['sentiment'] = df['rating'].apply(lambda x: 'Positive' if x >= 4 else ('Neutral' if x == 3 else 'Negative'))

# --- MODEL TRAINING ---
tfidf = TfidfVectorizer(max_features=2500)
X = tfidf.fit_transform(df['cleaned_review'])
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- DASHBOARD (ALL 10 QUESTIONS) ---
st.title("Al Echo: Your Smartest Conversational Partner")
st.markdown("### Sentiment Analysis & Business Insights")

# Q1 & Q2
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Overall Sentiment Proportion")
    st.plotly_chart(px.pie(df, names='sentiment', hole=0.3))

with col2:
    st.subheader("2. Sentiment Variation by Rating")
    st.plotly_chart(px.histogram(df, x="rating", color="sentiment", barmode="group"))

# Q3
st.subheader("3. Sentiment Keywords (Word Clouds)")
c1, c2, c3 = st.columns(3)
for i, sent in enumerate(['Positive', 'Neutral', 'Negative']):
    text = " ".join(df[df['sentiment'] == sent]['cleaned_review'])
    if text.strip():
        wc = WordCloud(background_color='white', width=400, height=300).generate(text)
        [c1, c2, c3][i].image(wc.to_array(), caption=f"{sent} Keywords")

# Q4
st.subheader("4. Sentiment Trends Over Time")
df_time = df.dropna(subset=['date']).copy()
df_time['month_year'] = df_time['date'].dt.to_period('M').astype(str)
trend = df_time.groupby(['month_year', 'sentiment']).size().reset_index(name='count')
st.plotly_chart(px.line(trend, x='month_year', y='count', color='sentiment'))

# Q5 & Q10
col3, col4 = st.columns(2)
with col3:
    st.subheader("5. Verified User Sentiment")
    st.plotly_chart(px.sunburst(df, path=['verified_purchase', 'sentiment']))

with col4:
    st.subheader("10. Common Negative Feedback Themes")
    neg_words = pd.Series(' '.join(df[df['sentiment'] == 'Negative']['cleaned_review']).split()).value_counts().head(10)
    st.table(neg_words)

# Q6
st.subheader("6. Are longer reviews more likely to be negative?")
st.plotly_chart(px.box(df, x="sentiment", y="review_length", color="sentiment"))

# Q7
st.subheader("7. Regional Sentiment Analysis")
st.plotly_chart(px.bar(df.groupby(['location', 'sentiment']).size().reset_index(name='count'), 
                       x='location', y='count', color='sentiment'))

# Q8 & Q9
col5, col6 = st.columns(2)
with col5:
    st.subheader("8. Sentiment across Platforms")
    st.plotly_chart(px.bar(df, x='platform', color='sentiment'))

with col6:
    st.subheader("9. Sentiment by ChatGPT Version")
    st.plotly_chart(px.area(df.groupby(['version', 'sentiment']).size().reset_index(name='count'), 
                            x='version', y='count', color='sentiment'))

# --- PERFORMANCE REPORT ---
st.divider()
st.header("Model Performance Report")
st.text(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
st.text("Detailed Classification Report:")
st.text(classification_report(y_test, y_pred))