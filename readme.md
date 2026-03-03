# 🎓 Campus Grievance Classifier

An AI-powered grievance management system for campuses that automatically classifies student complaints by **category**, **priority**, and routes them to the **responsible authority** — built on a fine-tuned DistilBERT multitask model.

---

## 🚀 Features

- 🔍 **Auto-categorizes** grievances (Academic, Hostel, Harassment, etc.)
- 🚨 **Priority detection** — High / Medium / Low
- 🏛️ **Authority mapping** — routes to the right department automatically
- 📊 **Confidence scoring** — flags low-confidence cases for manual review
- 🌐 **REST API** via Flask

---

## 🗂️ Project Structure

```
campus-grievance-classifier/
├── data/
│   └── grievances.json          # Training dataset
├── appp.py                      # Flask API server
├── train.py                     # Model training script
├── requirements.txt             # Python dependencies
└── README.md
```

> ⚠️ The `grievance_multitask_model/` folder is excluded from this repo due to size (~250MB). Follow the steps below to regenerate it locally.

---

## ⚙️ Setup & Installation

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/campus-grievance-classifier.git
cd campus-grievance-classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Train the Model

Make sure your dataset is at `data/grievances.json`, then run:

```bash
python train.py
```

This will:
- Fine-tune `distilbert-base-uncased` on your grievance data
- Save the trained model to `./grievance_multitask_model/`
- Output category & priority accuracy metrics

Training takes ~5–10 minutes on CPU, ~2 minutes on GPU.

---

## 🌐 Run the API Server

Once the model is trained:

```bash
python appp.py
```

Server starts at `http://localhost:5001`

### API Endpoints

#### `POST /classify`
Classify a grievance complaint.

**Request body:**
```json
{
  "complaint": "The hostel water supply has been broken for 3 days",
  "student_name": "Rahul Sharma",
  "student_id": "CS2021001",
  "email": "rahul@college.edu"
}
```

**Response:**
```json
{
  "success": true,
  "category": "Hostel",
  "priority": "High",
  "priority_badge": "High Priority",
  "priority_color": "red",
  "authority": "Chief Warden",
  "category_confidence": 0.9712,
  "priority_confidence": 0.9345,
  "overall_confidence": 0.9528,
  "needs_manual_review": false,
  "message": "Grievance assigned to Chief Warden with High priority."
}
```

#### `GET /health`
Check if the server and model are running.

```json
{ "status": "ok", "model": "loaded" }
```

---

## 🏛️ Authority Mapping

| Category | Responsible Authority |
|---|---|
| Academic | Dean Academic Affairs |
| Administrative | Registrar Office |
| Corruption | Anti-Corruption Cell |
| Examination | Examination Controller |
| Financial | Accounts Department |
| Harassment | Internal Complaints Committee |
| Health & Safety | Student Welfare Office |
| Hostel | Chief Warden |
| Infrastructure | Maintenance Department |
| Placement | Placement Cell |

---

## 📊 Model Architecture

- **Base model:** `distilbert-base-uncased`
- **Task:** Multitask classification (category + priority simultaneously)
- **Heads:** Two linear classification heads on top of the `[CLS]` token
- **Loss:** Sum of CrossEntropyLoss for both tasks
- **Confidence threshold:** 0.80 (below this → flagged for manual review)

---

## 📦 Dataset Format

`data/grievances.json` should follow this structure:

```json
[
  {
    "user": "Complaint: My exam result has not been updated despite revaluation.",
    "assistant": {
      "category": "Examination",
      "priority": "High"
    }
  }
]
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Flask** — REST API
- **HuggingFace Transformers** — DistilBERT
- **PyTorch** — Model training & inference
- **scikit-learn** — Evaluation metrics

---

## 📄 License

MIT License — free to use and modify.