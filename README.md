# 🌍 AEGIS — Geopolitical Conflict Risk Intelligence Platform

> **An end-to-end, leakage-free machine learning pipeline and interactive 3D WebGL geopolitical command center for forecasting conflict risk, simulating policy shocks, and visualizing global threat vectors.**

---

## ✨ Platform Highlights

### 🌐 Interactive 3D WebGL Globe & Ballistic Threat Engine
- **194-Country Risk Choropleth & 3D Light Beacons**: Real-time Three.js WebGL globe rendered from `world-atlas` polygons, dynamically colored by ML risk tier (**Low**, **Medium**, **High**, **Critical**) with atmospheric Fresnel glow, orbital reconnaissance satellites, and pulsing radar halos on Critical states.
- **Multi-Stage Ballistic Missile Animations**: Active geopolitical dispute corridors render dashed trajectory arcs, multi-part 3D missiles (nose cone, fuselage, 4 delta fins, flickering plasma exhaust plume), vertex-colored exhaust trails, launch pad ignition pulses, rotating target lock-on reticles, and dual-wave impact shockwaves.
- **Corridor Focus & Escalation Salvo**: Click any corridor in **Missile Arcs** to fly the camera to frame the trajectory, or trigger **Simulate Escalation** for a simultaneous multi-vector salvo.
- **2000–2023 Temporal Playback**: Scrub or auto-play across 24 years of historical geopolitical risk.

### 🧠 Country Intelligence Dossier & Real-Time SHAP
- Click any country on the 3D globe or watchlist to inspect:
  - **Exponential Risk Score (0–100)** & 4-class probability distribution
  - **Live SHAP TreeExplainer Attribution** (top positive and negative structural risk drivers)
  - **2000–2023 Historical Risk Trajectory**
  - **6 Composite Indices** (Political Instability, Economic Stress, State Fragility, Military Posture, Humanitarian Stress, Recurrence Risk)
  - **Track B Conflict Intensity Telemetry**

### 🎛️ What-If Policy & Geopolitical Shock Simulator
- Adjust 14 governance, economic, military, and humanitarian sliders (or load preset scenarios like *Military Junta*, *Famine Democracy*, *Petro-Autocracy*, *Acute Collapse*) to run live ML ensemble inference + SHAP attribution and project simulated risk directly onto the 3D globe.

### 🔬 ML Architecture & Leakage Firewall Lab
- **Out-of-Time Model Leaderboard** (2000–2017 Train → 2017–2021 Val → 2021–2023 Test), **Confusion Matrix**, **Global Feature Importance**, **Track B Regression**, and **2D PCA Geopolitical Archetypes**.

---

## 🤖 Enhanced ML Pipeline & Benchmarks

The original notebook pipeline (`Geo_Political_Conflict_Risk_Prediction.ipynb`) was enhanced in `backend/train_pipeline.py` with **backward-looking temporal momentum features** (`govt_stability_delta_1yr`, `inflation_delta_1yr`, `military_exp_delta_1yr`, `instability_rolling_3yr`, `economic_stress_rolling_3yr`) and **Extra Trees**, while strictly preserving the **Track A / Track B Leakage Firewall** (9 concurrent/consequence columns quarantined).

| Model | Macro F1 | Accuracy | Cohen's κ |
| :--- | :---: | :---: | :---: |
| **Random Forest** | **0.9408** | **95.67%** | **0.9397** |
| **Extra Trees** | **0.9408** | **95.67%** | **0.9397** |
| **XGBoost** | **0.9408** | **95.67%** | **0.9397** |
| **Stacking Ensemble** | **0.9408** | **95.67%** | **0.9397** |
| **LightGBM** | 0.9377 | 95.51% | 0.9387 |
| **Gradient Boosting** | 0.9350 | 95.19% | 0.9371 |
| **Logistic Regression** | 0.9117 | 93.27% | 0.9153 |

- **Track B Conflict Intensity Regression** (`GradientBoostingRegressor`): **R² = 0.8286**, MAE = `8.065`, RMSE = `10.221`
- **Unsupervised Geopolitical Archetypes**: K-Means (`k = 4`) + 2D PCA projection

---

## 🏗️ Project Structure

```text
Geo_Political_Conflict_Risk_Prediction_Using_ML/
├── backend/
│   ├── train_pipeline.py        # Enhanced leakage-free ML training & serialization
│   ├── main.py                  # FastAPI server (API + production SPA serving)
│   ├── requirements.txt         # Python dependencies
│   ├── data.xlsx                # Geopolitical dataset (2000–2023)
│   └── model_artifacts.pkl      # Pre-trained models, scaler, SHAP explainer & scored data
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Globe3D.tsx          # Three.js 3D Earth & multi-stage missile animations
│   │   │   ├── CountryDossier.tsx   # Country dossier, SHAP drivers & 24-yr trajectory
│   │   │   ├── SimulatorModal.tsx   # Real-time What-If Policy & Shock Simulator
│   │   │   └── ModelLabModal.tsx    # Model leaderboard, confusion matrix & PCA scatter
│   │   ├── data/isoMap.ts           # ISO-3166 numeric-to-alpha3 & risk palette
│   │   ├── api.ts                   # Typed API client
│   │   ├── types.ts                 # TypeScript interfaces
│   │   └── App.tsx                  # Command center layout & timeline scrubber
│   ├── package.json
│   └── vite.config.ts
├── Geo_Political_Conflict_Risk_Prediction.ipynb
├── geopolitical_conflict_coloured.xlsx
├── Dockerfile                   # Multi-stage Docker build (Node 22 + Python 3.11)
├── render.yaml                  # One-click Render Web Service blueprint
└── README.md
```

---

## 🚀 Running Locally

### 1. Start the FastAPI ML Backend
```bash
cd backend
pip install -r requirements.txt
# Optional: re-train the ML pipeline from scratch
python train_pipeline.py
# Start API server
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Start the React + Three.js Frontend
```bash
cd frontend
npm install
npm run dev
```
Open **http://127.0.0.1:5173/** in your browser.

---

## ☁️ Deploying Live (Docker / Render / Railway)

The repository includes a multi-stage `Dockerfile` and `render.yaml` that builds the React frontend and serves both the SPA and `/api/*` endpoints from a single FastAPI container:

```bash
docker build -t aegis-conflict-risk .
docker run -p 8000:8000 aegis-conflict-risk
```

On **Render**: Connect this GitHub repository as a **Blueprint** (`render.yaml`) or **Docker Web Service** — it will build and expose the full-stack application automatically with health checks on `/api/health`.

---

## 👨‍💻 Author

**Neelabh** — Machine Learning • Data Science • Computational Geopolitics • Explainable AI
