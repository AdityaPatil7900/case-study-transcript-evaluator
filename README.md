# case-study-transcript-evaluator

📘 Case Study — Transcript Scoring Engine
Automated Rubric-Based Transcript Evaluation (Streamlit + Python)

Author: Aditya Jaypalsing Patil
📧 adityapatil11aj@gmail.com

🔗 LinkedIn - https://www.linkedin.com/in/aditya-patil-aj7900/

---

## 🚀 Project Overview

This project is a Transcript Evaluation System built for the Nirmaan AI Internship Case Study.

It automatically evaluates a student's spoken introduction using:

- A rubric Excel sheet
- A transcript text file
- Rule-based scoring (keywords + length)
- Optional semantic scoring using embeddings
- A Streamlit web app for interactive scoring

🔥 **Key Feature:** The project handles extremely messy Excel rubrics, converts them into a clean CSV, and evaluates any transcript using a weighted scoring model.

---

## 📁 Repository Structure

```
case-study-transcript-evaluator/
│
├── app_streamlit.py            → Main Streamlit web app
├── score_engine.py             → Core scoring engine
├── run_example.py              → CLI tester (scores sample transcript)
│
├── Case study for interns.xlsx → Original rubric file (input)
├── Sample text for case study.txt → Sample transcript (input)
├── rubric_clean.csv            → Clean rubric produced by parser
├── sample_result.json          → Output example from run_example.py
│
└── README.md                   → This file
```

---

## 🧠 What the Project Does

### ✅ 1. Reads the Rubric (Even if Messy)

The parser:

- Detects headers automatically
- Extracts criteria, keywords, weights
- Cleans and generates a usable structured rubric

### ✅ 2. Evaluates Transcripts

Each criterion is scored using:

- Keyword presence
- Length check (min/max words)
- Semantic similarity (optional)

### ✅ 3. Streamlit Web App

Upload:

- Rubric Excel
- Transcript (.txt)

Get:

- Per-criterion score
- Keyword match report
- Length analysis
- JSON downloadable result

---

## 🛠️ Tech Stack

| Technology | Role |
|------------|------|
| Python | Programming Language |
| Streamlit | Web App Interface |
| Pandas | Rubric parsing & data handling |

---

## 🚀 Getting Started

### 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/AdityaPatil7900/case-study-transcript-evaluator.git
cd case-study-transcript-evaluator

# Install dependencies
pip install streamlit pandas
```

### ▶️ Run the web app

```bash
streamlit run app_streamlit.py
```

Upload a rubric Excel file and a transcript (.txt) to get per-criterion scores, a keyword match report, and a downloadable JSON result.

### ▶️ Run the CLI example

```bash
python run_example.py
```

Scores the included sample transcript against the cleaned rubric and writes the result to `sample_result.json`.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Aditya Jaypalsing Patil**
🔗 [LinkedIn](https://www.linkedin.com/in/aditya-patil-aj7900/)
🔗 [GitHub](https://github.com/AdityaPatil7900)

---

> ⭐ Star this repo if you find it useful.
