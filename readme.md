🏥 Clinical Triage Sequencer
Reinforcement Learning Environment for Real-Time Hospital Decision Making


🚀 Overview
Emergency departments operate under severe constraints:
Limited doctors, ICU beds, and equipment
High and unpredictable patient inflow
Patients with varying severity and urgency

This project presents a Reinforcement Learning (RL) environment that models real-time clinical triage, where an agent must decide:

Which patient to treat first to maximize survival and efficiency under constraints

🎯 Problem Statement
Manual triage systems are:

Time-consuming
Inconsistent
Prone to human error

Delays in prioritization can lead to:

Patient deterioration
Increased mortality

💡 Solution Approach
We formulate triage as a sequential decision-making problem:

The agent observes hospital state
Selects actions (treat / wait)
Receives reward signals
Optimizes long-term outcomes

The system is implemented using OpenEnv, enabling scalable RL experimentation.

🧠 Environment Design
📊 Observation Space
{
  patient_list: [
    {severity_score, waiting_time, deterioration_rate, age, condition},
    ...
  ],
  available_doctors,
  available_ICU_beds,
  available_equipment,
  current_time,
  emergency_flag,
  incoming_patient_rate
}
🤖 Action Space
treat(patient_id)
wait
🏆 Reward Function

Positive Rewards

+10 → Treat critical patient promptly
+5 → Treat moderate patient
Efficiency bonus

Negative Rewards

-10 → Delay critical patient
-6 → Patient death
-3 → Incorrect prioritization
🔥 Objective
reward =
    survival_score
    - waiting_penalty
    - misprioritization_penalty
    + efficiency_bonus
🔁 Episode Definition

Each episode simulates a complete hospital shift:

Patient arrivals → Agent decisions → State updates → Episode end
🧪 Task Configurations
Task	Characteristics
🟢 Easy	Stable flow, clear severity
🟡 Medium	Noisy data, hidden deterioration
🔴 Hard	Emergency spikes, resource shortages, high uncertainty
🧠 Agent Strategy

A multi-factor heuristic policy is implemented as a baseline:

Key Features
Priority scoring using severity, waiting time, and deterioration
Future risk estimation
Critical patient override
Task-aware adjustments
Emergency-aware prioritization


📊 Results
Task	Score
Easy	~0.16–0.20
Medium	~0.36
Hard	~0.20–0.30

🔍 Key Insights
Heuristic policies perform well in structured environments
Performance degrades under uncertainty and stochastic dynamics

👉 This motivates the use of RL-based learning agents (e.g., PPO, DQN)

⚙️ System Architecture
OpenEnv Environment
        ↓
FastAPI Server
        ↓
HTTP Client (EnvClient)
        ↓
Inference Agent

▶️ Getting Started
1. Start Server
set PYTHONPATH=.
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
2. Run Agent
python inference.py --task easy
python inference.py --task medium
python inference.py --task hard
3. Test with Different Seeds
python inference.py --task hard --seed 123

⚠️ Limitations
Heuristic-based (no learning yet)
Performance varies across stochastic scenarios
Hard task still exhibits instability

🚀 Future Work
Train RL agents (PPO / DQN)
Improve robustness under uncertainty
Incorporate fairness constraints
Integrate real-world clinical datasets

🧠 Key Insight
Simple heuristics are effective in controlled settings,
but adaptive learning is essential for real-world complexity.

🏆 Project Highlights
Real-world healthcare application
RL-based formulation of triage
Multi-objective optimization
Scalable OpenEnv implementation
Strong baseline for future RL training

👨‍💻 Author
Lurdu Raju Pudota
Jagadeesh Puli
Uvrdhveswara Chowdary Tatineni