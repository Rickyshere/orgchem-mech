import os
from pathlib import Path
import benchmarks.run_forward_prediction_benchmark as b

ROOT = Path(__file__).resolve().parent
lt = b.evaluate_lutao_suite()
print(f"Lu Tao: {lt['passed']}/{lt['total']} ({lt['accuracy']*100:.2f}%)")
print("Failed:", lt['failed'])
stress_path = Path(
    os.environ.get(
        "ORGCHEM_STRESS_SET_PATH",
        str(ROOT / "data" / "external" / "organic_mech_benchmark" / "out" / "stress_set.jsonl"),
    )
)
st = b.evaluate_stress_set(stress_path)
print(f"oMe-Gold 79 Top-1: {st['top1_hits']}/{st['total']} ({st['top1_accuracy']*100:.2f}%)")
print(f"oMe-Gold 79 Top-4: {st['top4_hits']}/{st['total']} ({st['top4_accuracy']*100:.2f}%)")
