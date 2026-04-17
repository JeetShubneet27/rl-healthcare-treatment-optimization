# 🧠 RL-Based Treatment Optimization System

A reinforcement learning system that learns optimal treatment strategies using a simulated multi-dimensional patient environment.

---

## 🚀 Overview

This project models healthcare decision-making as a **sequential optimization problem**:

State → Action → Next State → Reward → Learning

Instead of predicting outcomes, the system **learns what action to take next**.

---

## ⚙️ Features

* Multi-feature patient state (glucose, BP, heart rate, BMI, age)
* PPO-based reinforcement learning
* Custom synthetic patient environment
* Adaptive treatment policy
* Live demo + custom input testing

---

## 📊 Results

* ✅ ~57% improvement over random baseline
* ✅ Stable convergence toward target health state
* ✅ Adaptive decision-making behavior

---

## 🧪 Demo

Run:

```bash
python demo.py
```

Example output:

```text
Glucose: 200 → 110 → 100 (stabilizing)
```

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 🧠 Key Insight

Traditional ML predicts outcomes.
This system learns **optimal decisions over time**.

---

## ⚠️ Disclaimer

This is a simulation-based prototype and not intended for real clinical use.

---

## 👨‍💻 Author

Shubneet
