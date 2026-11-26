
from person2_quantum_engine.state_prep_loader import load_state_preparation
from person2_quantum_engine.payoff_oracle import build_payoff_oracle

print("PAYOFF ORACLE NUMERICAL DIAGNOSTICS")
print("=" * 85)

for n in range(3, 9):
    loaded = load_state_preparation(n)
    result = build_payoff_oracle(loaded, c_approx=0.1)

    print(f"\nn = {n}")
    print(f"Maximum node error       : {result.max_node_payoff_error:.12e}")
    print(f"Weighted node error      : {result.weighted_node_payoff_error:.12e}")
    print(f"Expected payoff error    : {result.expected_payoff_error:.12e}")
    print(f"Exact expected payoff    : {result.exact_expected_scaled_payoff:.12e}")
    print(f"Gate expected payoff     : {result.gate_expected_scaled_payoff:.12e}")
    print(f"Statevector probability  : {result.statevector_good_probability:.12e}")
