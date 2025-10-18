import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt


error = ctrl.Antecedent(np.linspace(-10, 10, 201), 'error')
delta = ctrl.Antecedent(np.linspace(-5, 5, 201), 'delta')
power = ctrl.Consequent(np.linspace(-100, 100, 201), 'power')

error['negatif'] = fuzz.trimf(error.universe, [-10, -5, 0])
error['nol'] = fuzz.trimf(error.universe, [-2, 0, 2])
error['positif'] = fuzz.trimf(error.universe, [0, 5, 10])

delta['negatif'] = fuzz.trimf(delta.universe, [-5, -2, 0])
delta['nol'] = fuzz.trimf(delta.universe, [-1, 0, 1])
delta['positif'] = fuzz.trimf(delta.universe, [0, 2, 5])

power['rendah'] = fuzz.trimf(power.universe, [-100, -60, -20])
power['sedang'] = fuzz.trimf(power.universe, [-30, 0, 30])
power['tinggi'] = fuzz.trimf(power.universe, [20, 60, 100])


rules = [
    ctrl.Rule(error['negatif'] & delta['negatif'], power['rendah']),
    ctrl.Rule(error['negatif'] & delta['nol'], power['rendah']),
    ctrl.Rule(error['negatif'] & delta['positif'], power['sedang']),
    ctrl.Rule(error['nol'] & delta['negatif'], power['rendah']),
    ctrl.Rule(error['nol'] & delta['nol'], power['sedang']),
    ctrl.Rule(error['nol'] & delta['positif'], power['tinggi']),
    ctrl.Rule(error['positif'] & delta['negatif'], power['sedang']),
    ctrl.Rule(error['positif'] & delta['nol'], power['tinggi']),
    ctrl.Rule(error['positif'] & delta['positif'], power['tinggi'])
]


ctrl_system = ctrl.ControlSystem(rules)
sim = ctrl.ControlSystemSimulation(ctrl_system)


test_cases = [(-5, -1), (0, 0.5), (5, 2)]
print("=== Hasil Uji FIS ===")
for e, d in test_cases:
    sim.input['error'] = e
    sim.input['delta'] = d
    sim.compute()
    print(f"error={e}, delta={d} → power={sim.output['power']:.2f}")


E = np.linspace(-10, 10, 30)
D = np.linspace(-5, 5, 30)
Z = np.zeros((len(D), len(E)))

for i, e in enumerate(E):
    for j, d in enumerate(D):
        try:
            sim = ctrl.ControlSystemSimulation(ctrl_system)
            sim.input['error'] = e
            sim.input['delta'] = d
            sim.compute()
            Z[j, i] = sim.output['power']
        except KeyError:
            Z[j, i] = np.nan


E_, D_ = np.meshgrid(E, D)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(E_, D_, Z, cmap='viridis', edgecolor='none', alpha=0.9)

ax.set_title('Permukaan FIS - Kontrol Pemanas', fontsize=14, pad=15)
ax.set_xlabel('Error', fontsize=12)
ax.set_ylabel('Delta', fontsize=12)
ax.set_zlabel('Power', fontsize=12)
ax.view_init(elev=25, azim=225)
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Output Power')

plt.tight_layout()
plt.show()