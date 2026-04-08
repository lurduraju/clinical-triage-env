# 🏥 Clinical Triage Sequencer

### Reinforcement Learning for Real-Time Hospital Decision Making

---

## 🚀 Overview

Emergency departments operate under **high pressure and uncertainty**:

* Limited doctors, ICU beds, and equipment
* Unpredictable patient inflow
* Patients with varying severity levels

This project builds a **Reinforcement Learning (RL) environment** where an agent learns to **prioritize patients optimally** under real-world constraints. 

---

## 🎯 Problem Statement

Traditional triage systems are:

* ⏱️ Time-consuming
* ⚖️ Inconsistent across practitioners
* ❌ Prone to human error

Poor prioritization can lead to:

* Patient deterioration
* Increased mortality

---

## 🤖 Why Reinforcement Learning?

Unlike rule-based systems, RL:

* 🔄 Adapts to dynamic hospital conditions
* 📈 Learns from long-term outcomes
* 🌊 Handles uncertainty in patient arrivals
* ⚖️ Optimizes trade-offs (severity, wait time, resources)

👉 Perfect for **real-time, high-stakes decision making**

---

## 💡 Solution Approach

We model triage as a **sequential decision-making problem**:

```
State → Action → Reward → Next State
```

The agent continuously learns to improve decisions over time.

---

## 🧩 Environment Flow

1. Observe hospital state
2. Select action
3. Receive reward
4. Transition to next state

---

## 🧠 OpenEnv API

```python
reset()        # Initialize environment  
step(action)   # Execute action  
state()        # Get full internal state  
```

---

## 📊 Observation Space

```json
{
  "patient_list": [
    {
      "severity_score": float,
      "waiting_time": int,
      "deterioration_rate": float,
      "age": int,
      "condition": "string"
    }
  ],
  "available_doctors": int,
  "available_ICU_beds": int,
  "available_equipment": int,
  "current_time": int,
  "emergency_flag": bool,
  "incoming_patient_rate": float
}
```

---

## 🤖 Action Space

* `treat(patient_id)` → Treat a patient
* `assign_resource(patient_id, resource)` → Allocate resources
* `wait` → Delay decision

---

## 🏆 Reward Function

### ✅ Positive Rewards

* +10 → Treat critical patient quickly
* +5 → Treat moderate patient

### ❌ Negative Rewards

* −10 → Delay critical patient
* −6 → Patient death
* −3 → Wrong prioritization

---

## 📈 Episode Scoring

```
Score =
0.4 × Survival Rate +
0.2 × Triage Accuracy +
0.2 × (1 / (1 + Avg Wait Time)) +
0.1 × Resource Utilization +
0.1 × Fairness Score
```

✔️ Normalized to [0, 1]
✔️ Stable and bounded contributions

---

## 🎯 Objective

Maximize:

* 🧬 Survival rate
* 🎯 Decision accuracy
* ⚡ Efficiency
* ⚖️ Fairness

---

## 🔁 Episode Definition

Each episode simulates a **hospital shift**:

* Patient arrivals
* Agent decisions
* Resource allocation
* Outcome evaluation

---

## 🧪 Task Configurations

| Task      | Description                          |
| --------- | ------------------------------------ |
| 🟢 Easy   | Stable environment                   |
| 🟡 Medium | Noisy observations                   |
| 🔴 Hard   | Emergency spikes + resource scarcity |

---

## 🧠 Baseline Agent (Heuristic Policy)

Priority score:

```
Priority =
2 × severity +
0.7 × waiting_time +
3 × deterioration +
future_risk +
emergency_bonus
```

### Key Features:

* 🚨 Critical override
* ⏳ Wait-time awareness
* 📉 Deterioration prediction
* ⚡ Emergency handling

👉 Always treats highest-priority patient

---

## 📊 Baseline Results

| Task   | Score       |
| ------ | ----------- |
| Easy   | 0.16 – 0.20 |
| Medium | ~0.36       |
| Hard   | 0.20 – 0.30 |

### 📌 Insights

* Medium performs best due to structured uncertainty
* Hard exposes heuristic limitations
* RL methods (PPO, DQN) needed

---

## ⚙️ System Architecture

```
OpenEnv Environment
        ↓
FastAPI Server
        ↓
Client (HTTP/WebSocket)
        ↓
Inference Agent
```

---

## 🔄 System Flow

1. Client sends request
2. Server updates environment
3. Agent receives observation
4. Agent selects action
5. Environment transitions

---

## ▶️ Usage

### Run Server

```bash
set PYTHONPATH=.
python -m uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Run Agent

```bash
python inference.py --task easy --openenv-url http://127.0.0.1:7860
python inference.py --task medium --openenv-url http://127.0.0.1:7860
python inference.py --task hard --openenv-url http://127.0.0.1:7860
```

### Docker

```bash
docker build -t triage-env .
docker run -p 7860:7860 triage-env
```

### Test API

```bash
curl -X POST http://localhost:7860/reset
```

---

### Test /reset Endpoint
```bash
curl -X POST https://lurdu-clinical-triage-env.hf.space/reset
```
## ⚠️ Limitations

* Heuristic baseline (no learning)
* Performance variability
* Hard task remains challenging

---

## 🚀 Future Work

* Train RL agents (PPO, DQN)
* Improve robustness
* Add fairness-aware policies
* Integrate real clinical datasets

---

## 🧠 Key Insight

> Heuristics work in structured settings,
> but adaptive RL is essential for real-world complexity.

---

## 🏆 Why This Project Stands Out

* 🏥 Real-world healthcare application
* 🤖 RL-based intelligent system
* 🎯 Multi-objective optimization
* ⚙️ OpenEnv compliant
* 📈 Scalable design

---

## 👨‍💻 Authors

* Lurdu Raju Pudota
* Jagadeesh Puli
* Uvrdhveswara Chowdary Tatineni

---
