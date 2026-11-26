
from person2_quantum_engine.state_prep_loader import load_state_preparation
from person2_quantum_engine.payoff_oracle import build_payoff_oracle

loaded = load_state_preparation(8)
result = build_payoff_oracle(loaded, c_approx=0.1)

print("n =", result.n)
print("Maximum node error:", result.max_node_payoff_error)
print("Weighted node error:", result.weighted_node_payoff_error)
print("Expected payoff error:", result.expected_payoff_error)
print("Exact expected scaled payoff:", result.exact_expected_scaled_payoff)
print("Gate expected scaled payoff:", result.gate_expected_scaled_payoff)
print("Raw IQAE probability:", result.statevector_good_probability)
