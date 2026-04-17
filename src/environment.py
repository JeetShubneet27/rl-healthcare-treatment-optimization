import gym
from gym import spaces
import numpy as np

class PatientEnv(gym.Env):
    def __init__(self):
        super(PatientEnv, self).__init__()

        self.observation_space = spaces.Box(
            low=np.array([40, 80, 50, 15, 20, -50]),
            high=np.array([400, 180, 150, 40, 80, 50]),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(3)

        self.state = None
        self.prev_glucose = None
        self.steps = 0
        self.max_steps = 50

    def reset(self):
        glucose = np.random.uniform(150, 250)
        bp = np.random.uniform(120, 160)
        hr = np.random.uniform(70, 110)
        bmi = np.random.uniform(20, 35)
        age = np.random.uniform(30, 70)

        self.prev_glucose = glucose
        trend = 0

        self.state = np.array([glucose, bp, hr, bmi, age, trend], dtype=np.float32)
        self.steps = 0

        return self.state

    def step(self, action):
        glucose, bp, hr, bmi, age, trend = self.state

        if action == 0:   
            glucose += 15
            bp += 3

        elif action == 1: 
            glucose -= 8

        else:             
            glucose -= 20
            bp -= 3

        glucose += np.random.normal(0, 2)
        bp += np.random.normal(0, 1)
        hr += np.random.normal(0, 2)

        new_trend = glucose - self.prev_glucose
        self.prev_glucose = glucose

        glucose = np.clip(glucose, 40, 400)
        bp = np.clip(bp, 80, 180)
        hr = np.clip(hr, 50, 150)

        self.state = np.array([glucose, bp, hr, bmi, age, new_trend], dtype=np.float32)

        reward = -((glucose - 100) ** 2) \
                 - 0.3 * ((bp - 120) ** 2) \
                 - 0.1 * ((hr - 80) ** 2)

        self.steps += 1
        done = self.steps >= self.max_steps

        return self.state, reward, done, {}