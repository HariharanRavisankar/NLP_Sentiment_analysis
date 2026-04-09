# Al Echo: Smartest Conversational Partner - Sentiment Analysis Dashboard

This project is a comprehensive Natural Language Processing (NLP) application designed to analyze user reviews of a ChatGPT-style application. The goal is to classify reviews as Positive, Neutral, or Negative to gain actionable insights into customer satisfaction and product performance.

---

## Project Overview
* **Domain**: Customer Experience & Business Analytics.
* **Objective**: Analyze user feedback to identify common concerns, monitor brand reputation, and prioritize feature enhancements.
* **Solution**: A machine learning pipeline integrated into an interactive Streamlit dashboard.

---

## Technical Stack
* **Language**: Python.
* **Libraries**: Pandas, NLTK, Scikit-learn.
* **Models**: Logistic Regression.
* **Deployment**: Streamlit.

---

## Key Questions Answered
The dashboard provides visual answers to the following 10 strategic questions:
1.  **Overall Sentiment**: Proportion of positive, neutral, and negative reviews.
2.  **Sentiment vs. Rating**: Identifying mismatches between star ratings and text.
3.  **Keywords**: Word clouds identifying common themes in sentiment classes.
4.  **Trend Analysis**: Tracking sentiment shifts over time.
5.  **Verified Status**: Sentiment differences between verified and non-verified users.
6.  **Review Length**: Correlation between feedback detail and sentiment.
7.  **Regional Insights**: Sentiment distribution across different user locations.
8.  **Platform Comparison**: Experience differences between Web and Mobile.
9.  **Version Analysis**: Impact of software updates on user satisfaction.
10. **Negative Themes**: Pinpointing recurring pain points in negative feedback.

---

## Dataset Explanation
The project utilizes the chatgpt_style_reviews_dataset.xlsx, which includes the following features:
* **Review/Title**: The primary text for NLP analysis.
* **Rating**: Numerical score from 1 (Very Poor) to 5 (Excellent).
* **Platform/Version**: Metadata for technical experience tracking.
* **Verified Purchase**: Indicates if the user is a verified or paying subscriber.

---

## Installation & Usage
1.  **Clone the Repository**:
    ```bash
    git clone <your-repository-link>
    ```
2.  **Install Dependencies**:
    ```bash
    pip install pandas plotly scikit-learn nltk streamlit wordcloud
    ```
3.  **Setup Data**:
    Place the CSV file in a folder named Data within the project root.
4.  **Launch the App**:
    ```bash
    streamlit run app.py
    ```

---

## Evaluation Metrics
The model is evaluated using
