import numpy as np
import random
from src.environment import PatientEnv

def evaluate_model(model, steps=50):

    env = PatientEnv()
    initial_state = env.reset()

    obs = initial_state.copy()
    original = []
    predicted = []

    for _ in range(steps):
        original.append(obs[0])
        action, _ = model.predict(obs)
        obs, _, done, _ = env.step(action)
        predicted.append(obs[0])
        if done:
            break

    env = PatientEnv()
    env.state = initial_state.copy()
    env.prev_glucose = initial_state[0]
    env.steps = 0

    obs = env.state
    random_pred = []

    for _ in range(steps):
        action = random.randint(0, 2)
        obs, _, done, _ = env.step(action)
        random_pred.append(obs[0])
        if done:
            break

    def mae(x):
        return np.mean(np.abs(np.array(x) - 100))

    return {
        "original": original,
        "rl": predicted,
        "random": random_pred,
        "mae_original": mae(original),
        "mae_rl": mae(predicted),
        "mae_random": mae(random_pred),
        "improvement": ((mae(random_pred) - mae(predicted)) / mae(random_pred)) * 100
    }