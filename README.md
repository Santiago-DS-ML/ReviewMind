# 🧠 ReviewMind — AI-Powered Customer Review Intelligence Platform

## 📌 Project Overview

ReviewMind is an AI-powered NLP application designed to automatically analyze customer reviews and transform unstructured feedback into actionable business insights.

The application uses modern Natural Language Processing techniques such as semantic embeddings, clustering, semantic search, and Large Language Models (LLMs) to help businesses better understand customer opinions, recurring issues, and improvement opportunities.

---

# 🎯 Objectives

- Automatically detect major themes in customer reviews
- Identify recurring customer frustrations and positive feedback
- Generate AI-powered business insights and recommendations
- Enable semantic search across customer opinions
- Build a modern AI application combining NLP and business intelligence

---

# 🚀 Features

## 📂 CSV Upload

Upload any dataset containing customer reviews or comments.

---

## 🧹 Text Cleaning

Automatic preprocessing and normalization of textual data.

---

## 🧠 Semantic Embeddings

Uses the Transformer model:

```python
all-MiniLM-L6-v2
```

to convert reviews into semantic vector representations.

---

## 🔍 Intelligent Clustering

Uses HDBSCAN to automatically group similar customer opinions without manually selecting the number of clusters.

---

## 🤖 AI-Generated Insights

Gemini LLM automatically generates:

- Cluster names
- Main topics
- Business insights
- Strategic recommendations

---

## 🔎 Semantic Search

Search customer opinions by meaning rather than exact keywords.

Example:

```text
battery problem
```

can retrieve:

- "poor battery life"
- "battery drains fast"
- "battery overheating"

---

# 🛠️ Technologies Used

- Python
- Streamlit
- Sentence Transformers
- HDBSCAN
- Scikit-learn
- Gemini API
- Semantic Search
- NLP & LLMs

---

# 🧠 NLP Pipeline

```text
Customer Reviews
        ↓
Text Cleaning
        ↓
Transformer Embeddings
        ↓
HDBSCAN Clustering
        ↓
LLM Cluster Analysis
        ↓
Business Insights
        ↓
Semantic Search
```

---

# 💡 Business Value

ReviewMind helps companies:

- Understand customer perception
- Detect product issues automatically
- Improve customer experience
- Monitor recurring complaints
- Support marketing and product decisions

---

# 📊 Example Use Cases

- E-commerce review analysis
- Product feedback monitoring
- Brand reputation analysis
- Customer experience analytics
- Market intelligence

---

# ⚙️ Installation

## Clone repository

```bash
git clone https://github.com/your-username/reviewmind.git
cd reviewmind
```

---

## Install dependencies

```bash
pip install -r requirements.txt
```

---

## Add Gemini API Key

Create Streamlit secrets:

```toml
GEMINI_API_KEY = "your_api_key"
```

---

## Run the application

```bash
streamlit run app.py
```

---

# 📌 Future Improvements

- Sentiment analysis dashboard
- Advanced visual analytics
- Multi-language support
- Topic evolution tracking
- Exportable reports
- Real-time review monitoring

---

# 👨‍💻 Author

Project developed as part of a data science and AI learning journey focused on marketing analytics, NLP, and business-oriented AI systems.

---

# 🔥 Key Takeaway

This project demonstrates how modern AI techniques such as Transformers, semantic search, clustering, and LLMs can be combined to transform raw customer feedback into strategic business intelligence.
