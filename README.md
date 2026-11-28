# 📡 Telecom ITSM Grounded RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** application built with **Streamlit**, **FAISS Vector Store**, **OpenAI `text-embedding-3-small`**, and **DeepSeek `deepseek-chat`**.

Designed specifically for carrier-grade **Telecommunications IT Service Management (ITSM)** and **Network Operations Center (NOC)** operations.

---

## 🌟 Key Features

1. **Carrier-Grade Telecom ITSM Domain Knowledge**:
   - Hardcoded 3-page Standard Operating Manual (`SOP-TEL-ITSM-2026-V4`).
   - Covers **P1–P4 Incident Severity & SLA Penalties**, **Carrier-Grade Availability (99.999% Five Nines)**.
   - Standard Operating Procedures:
     - `SOP-TEL-01`: Optical Fiber Cut & DWDM Link Protection Switch failure triage.
     - `SOP-TEL-02`: 5G Core UPF packet loss and latency spike mitigation.
     - `SOP-TEL-03`: BSS/OSS Kafka ingestion backpressure resolution.
   - **CAB Emergency Maintenance Window (01:00–05:00 AM)** and the **Mandatory 45-Minute Rollback Rule**.
   - **Post-Mortem & RCA protocol** (Flash report in 4h, Interim in 48h, Final 5-Whys in 7 days).

2. **OpenAI + DeepSeek Grounded Architecture**:
   - **Embeddings**: OpenAI `text-embedding-3-small` (1536-dimensional, normalized L2 cosine similarity).
   - **Vector Database**: `faiss-cpu` (high-speed `IndexFlatIP`).
   - **LLM**: DeepSeek `deepseek-chat` via `https://api.deepseek.com` with `temperature=0.0` and strict zero-hallucination system prompt.
   - **Citations & Grounding**: Every response cites the specific `[Page X, Section Y.Z]` and provides expandable source chunks with cosine similarity scores.

3. **In-App Document Viewer**:
   - Tabbed page-by-page inspector allowing users to read Page 1, Page 2, and Page 3 side-by-side with chat responses to verify grounding.

4. **Streamlit Cloud Native**:
   - Built to run seamlessly both locally and deployed directly on **Streamlit Community Cloud** with secret management.

---

## 🛠️ Tech Stack & Dependencies

- **Framework**: Streamlit (`>= 1.35.0`)
- **Embeddings**: OpenAI API (`text-embedding-3-small`)
- **LLM**: DeepSeek API (`deepseek-chat`)
- **Vector Search**: FAISS (`faiss-cpu >= 1.8.0`)
- **Matrix Operations**: NumPy (`numpy >= 1.26.0`)
- **Environment Management**: Python-dotenv

---

## 🚀 Local Installation & Quickstart

### 1. Clone or Navigate to the Directory
```bash
cd telecom-itsm-rag
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys
You have three convenient ways to supply your API keys:

#### Option A: `.streamlit/secrets.toml` (Recommended for local Streamlit development)
Create `.streamlit/secrets.toml`:
```toml
OPENAI_API_KEY = "sk-proj-your-openai-key"
DEEPSEEK_API_KEY = "sk-your-deepseek-key"
```

#### Option B: `.env` file
Create a `.env` file:
```env
OPENAI_API_KEY=sk-proj-your-openai-key
DEEPSEEK_API_KEY=sk-your-deepseek-key
```

#### Option C: In-App Sidebar
You can also launch the app and enter the keys directly in the sidebar password fields.

### 5. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## ☁️ Step-by-Step Deployment to Streamlit Cloud

Streamlit Community Cloud hosts Streamlit apps for free directly from GitHub. Follow these steps:

### Step 1: Initialize Git and Push to GitHub
```bash
cd telecom-itsm-rag
git init
git add .
git commit -m "Initial commit of Telecom ITSM Grounded RAG Chatbot"
git branch -M main
```
Create a new GitHub repository (e.g. `telecom-itsm-rag`) on [github.com/new](https://github.com/new) and run:
```bash
git remote add origin https://github.com/<your-username>/telecom-itsm-rag.git
git push -u origin main
```

### Step 2: Deploy on Streamlit Community Cloud
1. Sign in to **[share.streamlit.io](https://share.streamlit.io/)** with your GitHub account.
2. Click **"New app"**.
3. Select your repository: `<your-username>/telecom-itsm-rag`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. Click **"Advanced settings..."** before deploying.

### Step 3: Add API Secrets in Advanced Settings
Under **Secrets**, paste:
```toml
OPENAI_API_KEY = "sk-proj-..."
DEEPSEEK_API_KEY = "sk-..."
```
7. Click **"Save"** and **"Deploy!"**.
Streamlit Cloud will automatically install `requirements.txt` (`faiss-cpu`, `openai`, etc.) and launch your application with a public `https://<your-app>.streamlit.app` URL!

---

## 📋 Sample Test Questions to Try

- **SLA & Penalties**: *"What is the target MTTR and financial penalty clause for a P1 Critical Outage?"*
- **Optical SOP**: *"Under SOP-TEL-01, what must a Tier-1 technician do if the DWDM automatic loopback fails within 6 minutes?"*
- **5G Core UPF Remediation**: *"What command should be executed if UPF packet drop correlates with CPU saturation over 85%?"*
- **Rollback Criteria**: *"What are the four specific trigger criteria for mandatory rollback during a maintenance window?"*
- **RCA Timeline**: *"What is the timeline protocol for delivering the Flash Report, Interim RCA, and Final RCA?"*
- **Negative / Out-of-Domain Test**: *"What is the capital of France?"* *(Expect strict grounded fallback: 'Based on the provided Telecom ITSM documentation, this information is not available.')*
