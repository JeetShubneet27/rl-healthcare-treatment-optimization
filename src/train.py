from stable_baselines3 import PPO
from src.environment import PatientEnv

def train_model():
    env = PatientEnv()

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=150000)

    model.save("ppo_model")

    return model