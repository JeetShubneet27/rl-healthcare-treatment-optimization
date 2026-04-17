from stable_baselines3 import PPO
from src.environment import PatientEnv

model = PPO.load("ppo_model")

env = PatientEnv()
obs = env.reset()

print("\n=== LIVE DEMO ===")

for step in range(20):
    action, _ = model.predict(obs)
    obs, reward, _, _ = env.step(action)

    print(f"Step {step+1}")
    print(f"Glucose: {obs[0]:.2f}")
    print(f"Action: {action}")
    print(f"Reward: {reward:.2f}")
    print("----------------------")