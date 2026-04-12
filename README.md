---
title: Clinical Triage OpenEnv
emoji: 🏥
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
app_file: gradio_ui.py
pinned: false
license: mit
tags:
  - openenv
---

# 🏥 Clinical Triage Sequencer

> **An RL Environment for Real-Time Hospital Triage Decision Making**

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-brightgreen)](https://github.com/openenv)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](Dockerfile)

Welcome to the **Clinical Triage Sequencer**. This project introduces a real-world Reinforcement Learning (RL) environment where an agent acts as a hospital triage controller. It learns to prioritize incoming patients optimally under uncertainty and resource scarcity.

## 🎯 The Motivation

Emergency departments often operate under severe, dynamic constraints: limited doctors, ICU beds, and equipment, paired with high and unpredictable patient inflow. Traditional triage systems (like the Manchester Triage Scale) are time-consuming to execute manually and can be inconsistent across different practitioners when under pressure.

This OpenEnv simulates those high-stakes trade-offs. The agent has to handle emergency surges, diagnostic uncertainty (noise), and patient deterioration. It needs to look at the big picture rather than just immediate symptoms to prevent mortality.

---

## 🧠 Core OpenEnv API

This environment fully implements the standard OpenEnv interface. Evaluators can interact with it using these standard endpoints:

- `POST /reset` : Starts a new hospital shift episode and returns the initial observation.
- `POST /step` : Submits an action (like treating a patient) and returns the next observation and the reward.
- `GET /state` : Returns the full internal episode state and current grader score.

---

## 📊 Observation and Action Spaces

The agent must assess the queue of patients and the current hospital capacity in real time.

**Example Observation Output:**
```json
{
  "patient_list": [
    {
      "id": 0,
      "severity_score": 0.72,
      "waiting_time": 3,
      "condition": "sepsis_suspected",
      "age": 67,
      "deterioration_rate": 0.045,
      "needs_ICU": true,
      "uncertainty_level": 0.2,
      "arrival_time": 0
    }
  ],
  "available_doctors": 4,
  "available_ICU_beds": 3,
  "available_equipment": 6,
  "current_time": 5,
  "emergency_flag": false,
  "incoming_patient_rate": 0.8,
  "task": "easy",
  "done": false,
  "reward": 7.5
}
```

**Available Actions:**

You can take one of three actions at any step:
1. `{"action_type": "treat", "patient_id": 3}` — Use an available doctor to treat a patient.
2. `{"action_type": "assign_resource", "patient_id": 3, "resource_type": "icu_bed"}` — Reserve a specific resource for a patient.
3. `{"action_type": "wait"}` — Do nothing and advance the clock by one tick.

---

## 🧪 The Three Tasks

We've designed three specific curriculum tasks that test the agent's ability to handle different real-world pressures.

### 🟢 Easy: Stable Triage
- **The Setup:** A quiet night in the ER. Low patient arrival rate, plenty of resources, and no diagnostic noise.
- **The Goal:** The simplest test to see if the agent can learn basic severity-first prioritization without getting overwhelmed.

### 🟡 Medium: Noisy Triage with Surges
- **The Setup:** A standard, hectic day. Moderate patient inflow. We introduce Gaussian noise (σ=0.08) on patient severity to simulate real-world diagnostic uncertainty. There is a 12% probability of an emergency surge per step.
- **The Goal:** The agent must learn to hedge its bets and handle ambiguity while juggling slightly tighter resources.

### 🔴 Hard: Crisis Triage
- **The Setup:** A mass casualty event. Extreme patient inflow, high diagnostic noise, and heavily constrained resources (65% doctors, 55% ICU capacity). Furthermore, a hospital policy switch is forced mid-episode requiring ICU-first prioritization.
- **The Goal:** Pushes the agent to its limits. Tests if the model can adapt dynamically under extreme constraints when patients are deteriorating quickly.

---

## 🏆 Reward and Grading Design

Rather than just a binary win/loss at the end of the shift, the agent receives dense, continuous rewards. 

**Per-Step Rewards:**
- Treating a critical patient nets a high reward (+10.0), but that reward decays quickly the longer they are left waiting in the queue.
- Treating a low-severity patient gives a small positive reward (+1.5).
- Letting a patient wait when there are critical patients in the queue results in a heavy penalty (−10.0).
- If a patient deteriorates past the severity threshold and passes away, the agent takes a heavy hit (−6.0).

**The Final Grade [0.0 to 1.0]:**
The final score deterministically returned by the grader evaluates five different performance metrics:
```text
Score = 0.4 × Survival Rate
      + 0.2 × Triage Accuracy (Did they pick the mathematically best patient?)
      + 0.2 × Bounded Wait Time metric
      + 0.1 × Efficient Resource Utilisation
      + 0.1 × Fairness Score (Consistent wait times across the queue)
```

---

## ⚙️ Running the Environment Locally

If you are evaluating this project, everything is fully containerized and easy to run.

### 1. Standard Python Setup

```bash
git clone https://github.com/TatineniUvrdhveswara/Clinical-triage-openenv.git
cd Clinical-triage-openenv

pip install -r requirements.txt

# Run the OpenEnv ASGI server locally
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### 2. Docker Setup

```bash
# Build the image locally
docker build -t clinical-triage-env .

# Run the container (binds to port 8000 natively)
docker run -p 8000:8000 clinical-triage-env
```

Once running, you can test if the environment is responding properly by issuing a reset curl command to your local port:
```bash
curl -X POST http://localhost:8000/reset
```

---

## 🎮 Play as the Human Agent (Interactive Mode)

Because OpenEnv operates like a discrete time-step game, we wrote a script so you can run the environment locally and manually play the role of the Triage Controller yourself! We highly recommend trying this to get a feel for the mechanics.

1. Ensure your server is running locally (via Python or Docker on port 8000).
2. Open a new terminal and run:
   ```bash
   # Set PYTHONPATH on Windows/Mac so imports resolve cleanly
   export PYTHONPATH=.    # On Mac/Linux
   $env:PYTHONPATH="."    # On Windows PowerShell
   
   python interactive.py
   ```
3. You will be prompted with the patient queue, the time ticks, and your available standard resources. Type your actions (e.g., `treat 0`, `wait`, or `assign_resource 1 icu_bed`) and try to survive the shift without losing any patients!

---

## 🤖 Running Automated Inference

We have built a highly proficient heuristic baseline agent that natively evaluates all three tasks. It can also securely link up to an LLM via the Hugging Face router if you provide an API token.

To test the automated baseline agent against your running server, ensure these environment variables are set in your shell:

```bash
# (Optional) For LLM evaluation. The baseline heuristic runs fine without these.
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export HF_TOKEN=your_hf_token_here
```

Then, just run the inference script to watch the agent play out a full episode on all three task difficulties:
```bash
python inference.py --task all --seed 42 --openenv-url http://127.0.0.1:8000
```

**Expected Baseline Results:**
When executed, our baseline agent achieves reliable and reproducible scores scaling nicely with the difficulty:
- **Easy:** ~0.66
- **Medium:** ~0.90
- **Hard:** ~0.42

---

## 📁 Repository Structure
```text
clinical-triage-env/
├── openenv.yaml           # Defines the 3 tasks for the OpenEnv validator
├── Dockerfile             # Production container ready for HF Spaces
├── requirements.txt       # Dependencies
├── models.py              # Pydantic schemas (Action, Observation, State)
├── client.py              # Typed OpenEnv HTTP/WebSocket client
├── inference.py           # The main Inference script (baseline agent + LLM)
├── interactive.py         # Human-playable interactive simulation script!
└── server/
    ├── app.py             # FastAPI entry point
    ├── environment.py     # Core RL environment (reset/step/state)
    ├── tasks.py           # Task logic configurations (Easy/Medium/Hard)
    ├── grading.py         # Deterministic composite episode grader
    ├── rewards.py         # Per-step continuous reward calculation
    ├── cohort.py          # Stochastic patient generation logic
    └── patient_dynamics.py # Deterioration & survival mechanics
```

## 👨‍💻 Authors
Developed for the Scalar Hackathon Round 1 by:
- **Lurdu Raju Pudota**
- **Jagadeesh Puli**
- **Uvrdhveswara Chowdary Tatineni**
