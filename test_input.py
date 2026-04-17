from stable_baselines3 import PPO
import numpy as np

model = PPO.load("ppo_model")

state = np.array([[200, 150, 90, 28, 45, 10]], dtype=np.float32)

action, _ = model.predict(state)

print("Input State:", state)
print("Recommended Action:", action)