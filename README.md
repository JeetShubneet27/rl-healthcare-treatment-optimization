# RL-Based Treatment Optimization System

This project implements a reinforcement learning (PPO) model to learn optimal treatment strategies for maintaining patient health metrics.

## 🔬 Overview

The system models healthcare decision-making as a sequential process:

State → Action → Next State → Reward → Learning

It learns a policy that minimizes deviation from target health conditions.

## ⚙️ Features

- Multi-feature patient state (glucose, BP, heart rate, etc.)
- PPO-based reinforcement learning
- Custom synthetic patient environment
- Performance evaluation with baseline comparison
- Live demo and custom input testing

## 📊 Results

- ~57% improvement over random baseline
- Stable convergence toward target glucose levels
- Adaptive treatment decisions

## 🚀 How to Run

```bash
pip install -r requirements.txt
python main.py