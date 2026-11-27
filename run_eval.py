import benchmarks.run_forward_prediction_benchmark as b
lt = b.evaluate_lutao_suite()
print(f"Lu Tao: {lt['passed']}/{lt['total']} ({lt['accuracy']*100:.2f}%)")
print("Failed:", lt['failed'])
stress_path = b.Path(r"C:\Users\Ricky的工作站\.gemini\antigravity\scratch\organic_mech_benchmark\out\stress_set.jsonl")
st = b.evaluate_stress_set(stress_path)
print(f"oMe-Gold 79 Top-1: {st['top1_hits']}/{st['total']} ({st['top1_accuracy']*100:.2f}%)")
print(f"oMe-Gold 79 Top-4: {st['top4_hits']}/{st['total']} ({st['top4_accuracy']*100:.2f}%)")
