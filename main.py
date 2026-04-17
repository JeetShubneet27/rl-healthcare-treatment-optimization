from src.train import train_model
from src.evaluate import evaluate_model
import matplotlib.pyplot as plt

model = train_model()

results = evaluate_model(model)

print("\n===== FINAL RESULTS =====")
print("Original MAE:", results["mae_original"])
print("RL MAE:", results["mae_rl"])
print("Random MAE:", results["mae_random"])
print("Improvement (%):", results["improvement"])

plt.figure(figsize=(10,5))
plt.plot(results["original"], label="Original")
plt.plot(results["rl"], label="RL Policy")
plt.plot(results["random"], label="Random")
plt.axhline(y=100, linestyle='--', label="Target")
plt.legend()
plt.title("RL Treatment Optimization")
plt.xlabel("Time Step")
plt.ylabel("Glucose Level")
plt.show()