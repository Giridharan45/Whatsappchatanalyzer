# 🌐 WhatsApp Conversation Intelligence & Analytics

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NLP](https://img.shields.io/badge/NLP-TextBlob%20%7C%20TF--IDF-green)](https://textblob.readthedocs.io/)
[![Database](https://img.shields.io/badge/Database-SQLite3-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)
[![Tests](https://img.shields.io/badge/Tests-23%2F23%20Passing-brightgreen?logo=checkmarx)](test_suite.py)
[![License](https://img.shields.io/badge/Academic-MCA%20Mini--Project-purple)](docs/MCA_PROJECT_REPORT.md)

An enterprise-grade, privacy-first Python & Streamlit analytics application that ingests exported WhatsApp `.txt` chats and `.zip` exports with media, cleans and processes message streams, performs advanced conversation intelligence, social network analysis, sentiment modeling, and provides an integrated conversational AI chatbot assistant with exportable PDF and Excel reports.

Designed for academic excellence (MCA / B.Tech final and mini-project submissions), research analytics, and team communication intelligence.

---

## 🌟 Key Features

### 1. Robust Multi-Platform WhatsApp Ingestion
- **Android 12-Hour & 24-Hour Formats**: Parses `dd/mm/yy, hh:mm am/pm` and `dd/mm/yyyy, hh:mm`.
- **iOS Bracketed Format**: Parses `[dd/mm/yy, hh:mm:ss]`.
- **Multi-line Message Concatenation**: Safely retains message integrity across line breaks.
- **System Message Separation & Media Detection**: Automatically detects `<Media omitted>`, missed calls, security code changes, and group participant updates.
- **Unicode & Zero-Width Space Sanitization**: Strips hidden UTF-8 artefacts and formatting marks.
- **WhatsApp Chat Upload**: Analyze `.txt` chats or ZIP exports containing the chat and included media files.
- **Media Attachment Analysis**: Associate exported image, video, audio, and document files with chat messages; view file metadata and preview supported media in the app.
- **Integrated Media Breakdown**: Show image/audio/video counts in the dashboard chart, message explorer, chatbot media answers, and PDF report.

### 2. Executive Dashboard & Interactive KPIs
- **8 Metric KPI Summary**: Total Messages, Total Words, Active Users, Media Count, Links Shared, Emoji Count, Chat Span (days), and Average Messages per Day.
- **Date Range Slicing**: Live interactive date pickers to isolate custom analysis windows.
- **Global User Filter**: Easily toggle between overall conversation analysis and individual user drill-down.

### 3. Advanced Message Search & Querying
- Full-text case-insensitive keyword search across the entire conversation.
- Search filtering by specific participant and date range.
- One-click CSV export of search results.

### 4. Head-to-Head User Comparison
- Select any two participants for side-by-side behavioral benchmarking.
- Compares volume, word count, media count, URLs, emoji usage, average sentiment polarity, and average message length.

### 5. Response Time & Interaction Network Analysis
- **Response Latency**: Calculates average response delay (in minutes) between consecutive messages from different participants.
- **Social Interaction Graph**: Directional graph mapping reply interactions between participants using NetworkX with node sizing by activity.
- Identifies conversation drivers and central community hubs.

### 6. NLP Topic Extraction & Keyword Modeling
- **TF-IDF Keyword Extraction**: Identifies the most mathematically distinctive terms in the conversation.
- **N-Gram Phrase Modeling**: Extracts frequent bigrams and trigrams for contextual topic discovery.
- **High-Resolution WordCloud**: Stopword-filtered visual word clouds with modern colormaps.

### 7. Rich Emoji & Hyperlink Intelligence
- **Emoji Breakdown**: Frequency metrics, unique emoji count, user-specific emoji usage, and emoji percentage distribution.
- **URL & Domain Intelligence**: Extracts URLs, groups links by top-level web domain, and tracks most frequently shared links.

### 8. Media & Communication Flow Breakdown
- Breakdown of media files, text messages, links, and system notifications.
- Activity heatmaps (Day of Week vs. Hour of Day) to visualize peak communication hours.
- Monthly and daily message volume timelines.

### 9. Natural Language Sentiment Engine
- Sentiment polarity (-1.0 to +1.0) and subjectivity scoring using TextBlob.
- Classifies messages into Positive, Neutral, and Negative categories.
- User-specific sentiment scoreboards and chronological sentiment trajectories.

### 10. Privacy & Anonymization Mode
- Toggle **Privacy Mode** with 1 click to mask participant names (e.g., `User 1`, `User 2`, `User 3`) across the entire dashboard, charts, tables, and exports.
- Safeguards confidential conversations during presentations or public demos.

### 11. Upgraded AI Chatbot Assistant
- Natural language conversational assistant answering queries regarding:
  - *Who sent the most messages?*
  - *Compare User A and User B*
  - *How fast does Bob reply?*
  - *What links were shared?*
  - *What is the conversation sentiment?*
  - *What are the most active days/hours?*
- Date-range aware querying and suggested question chips for quick testing.

### 12. Automated Conversation Summary
- One-click executive summary synthesizing total volume, peak activity windows, most active participants, sentiment climate, and primary discussion themes.

### 13. Professional PDF & Excel / CSV Exports
- **Multi-Page Branded PDF Report**: Generated using `fpdf2`, featuring executive metrics, user tables, sentiment insights, and privacy status.
- **Multi-Tab Excel Workbook**: Complete dataset, daily stats, user rankings, and sentiment data ready for spreadsheet analysis.

### 14. SQLite Database Persistence
- Stores session snapshots, participant metrics, and chatbot inquiry logs in `whatsapp_analytics.db`.
- Built-in session history viewer with query review and session cleanup options.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| **Frontend Framework** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Data Visualizations** | Matplotlib, Seaborn, WordCloud, Altair |
| **Network Graphing** | NetworkX |
| **NLP & Text Mining** | TextBlob, NLTK, scikit-learn (TF-IDF), Emoji, URLExtract |
| **Document Generation** | fpdf2 (PDF), openpyxl (Excel) |
| **Database** | SQLite3 with context-managed connection safety |
| **Testing** | Python `unittest` suite |

---

## 🚀 Quick Start Guide

### 1. Clone or Open the Repository
```bash
git clone <repository_url>
cd whatsapp-conversation-intelligence
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows (PowerShell):
venv\Scripts\Activate.ps1

# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

To include attachments, export the WhatsApp chat using **More → Export chat → Include media**, then upload the resulting `.zip` file in the sidebar. The app associates files with message filenames when available, reports attachment metadata, and previews supported media. It does not perform OCR, audio transcription, or semantic analysis of media contents.

### 5. Run the Automated Unit Test Suite
```bash
python test_suite.py
```

---

## 📁 Project Architecture

```
whatsapp-conversation-intelligence/
├── app.py                         # Streamlit UI dashboard with 13 views + rightmost corner AI Assistant
├── preprocessor.py                # WhatsApp chat parsing, normalization & privacy masking
├── analyzer.py                    # Core analytics, TF-IDF, response times, network & sentiment
├── chatbot.py                     # Enhanced conversational AI intent engine
├── report_generator.py            # Multi-page branded PDF report generator (fpdf2)
├── database.py                    # SQLite persistence with thread-safe connection contexts
├── sample_chat.txt                # Test fixture / example WhatsApp export
├── test_suite.py                  # Comprehensive unit test suite covering all modules (23/23 Pass)
├── requirements.txt               # Production Python package requirements
├── run_app.bat                    # Windows 1-click application launcher
├── run_tests.bat                  # Windows 1-click test suite runner
├── run_app.sh                     # Linux / macOS launcher script
├── docs/
│   ├── MCA_PROJECT_REPORT.md      # Formal university MCA mini-project documentation & report
│   ├── VIVA_PREPARATION_NOTES.md  # 35+ technical Viva Voce Q&A preparation notes
│   ├── PRESENTATION_OUTLINE.md    # 15-slide presentation guide & speaker script
│   └── SYSTEM_ARCHITECTURE_AND_DFD.md # Architecture blueprints, DFD Level 0/1/2 & Sequence diagrams
└── README.md                      # Comprehensive project documentation
```

---

## ☁️ Deployment on Streamlit Community Cloud

1. Push this repository to GitHub (`git push origin main`).
2. Log in to [share.streamlit.io](https://share.streamlit.io).
3. Click **"New app"** and select your repository & branch.
4. Set Main file path: `app.py`.
5. Click **"Deploy"**. All dependencies in `requirements.txt` will automatically install in the cloud container.

---

## 📜 License & Academic Integrity
Developed as part of the MCA (Master of Computer Applications) curriculum. Suitable for academic project evaluation, viva voce defense, and real-world conversation analytics.
