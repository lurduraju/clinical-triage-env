# 🏥 Clinical Triage Sequencer

### Reinforcement Learning for Real-Time Hospital Decision Making

---

## 🚀 Overview

Emergency departments operate under **high pressure and uncertainty**:

- Limited doctors, ICU beds, and equipment  
- Unpredictable patient inflow  
- Patients with varying severity levels  

This project builds a **Reinforcement Learning (RL) environment** where an agent learns to **prioritize patients optimally** under real-world constraints.  

---

## 🎯 Problem Statement

Traditional triage systems are:

- ⏱️ Time-consuming  
- ⚖️ Inconsistent across practitioners  
- ❌ Prone to human error  

Poor prioritization can lead to:

- Patient deterioration  
- Increased mortality  

---

## 🤖 Why Reinforcement Learning?

Unlike rule-based systems, RL:

- 🔄 Adapts to dynamic hospital conditions  
- 📈 Learns from long-term outcomes  
- 🌊 Handles uncertainty in patient arrivals  
- ⚖️ Optimizes trade-offs  

---

## 💡 Solution Approach

We model triage as a **sequential decision-making problem**:


State → Action → Reward → Next State


---

## 🧩 Environment Flow

1. Observe hospital state  
2. Select action  
3. Receive reward  
4. Transition to next state  

---

## 🧠 OpenEnv API

```python
reset()  
step(action)  
state()  
📊 Observation Space
{
  "patient_list": [...],
  "available_doctors": 4,
  "available_ICU_beds": 3,
  "available_equipment": 6,
  "current_time": 0,
  "emergency_flag": false,
  "incoming_patient_rate": 0.3
}
⚙️ Action Space
Available Actions
Treat a patient
Assign resource (ICU/equipment)
Wait
🏆 Reward Function
Positive
+10 → Treat critical patient
+5 → Treat moderate patient
Negative
−10 → Delay critical
−6 → Patient death
−3 → Wrong prioritization
📈 Episode Scoring
Score =
0.4 × Survival Rate +
0.2 × Triage Accuracy +
0.2 × Wait Time +
0.1 × Resource Utilisation +
0.1 × Fairness
🎯 Objective
Maximize survival
Improve decision accuracy
Reduce wait time
Ensure fairness
🧪 Task Configurations
🟢 Easy

Stable environment

🟡 Medium

Noise + uncertainty

🔴 Hard

Emergency + resource constraints

⚙️ System Architecture
FastAPI + OpenEnv
        ↓
Gradio UI
        ↓
Inference Agent
▶️ Usage
Run Full System (UI + API)
python gradio_ui.py
Open UI
http://localhost:7860/
Test API
curl -X POST http://localhost:7860/api/reset
🤖 Run Agent
python inference.py --task easy --openenv-url http://127.0.0.1:7860/api
🐳 Docker
docker build -t triage-env .
docker run -p 7860:7860 -e OPENENV_BASE_URL=http://127.0.0.1:7860/api triage-env
🌐 Hugging Face API
curl -X POST https://lurdu-clinical.hf.space/api/reset
⚠️ Limitations
Heuristic baseline only
Hard task remains challenging
No deep RL training yet
🚀 Future Work
Train PPO / DQN models
Improve robustness
Add fairness constraints
Use real hospital datasets
🧠 Key Insight

Heuristics work in simple cases,
but adaptive RL is required for real-world complexity.

🏆 Highlights
Real-world healthcare application
RL-based decision system
OpenEnv compliant
Docker + UI ready
👨‍💻 Authors
Lurdu Raju Pudota
Jagadeesh Puli
Uvrdhveswara Chowdary Tatineni
