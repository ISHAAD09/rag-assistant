import json
from pathlib import Path

results = json.loads(Path("eval_data/ragas_results.json").read_text(encoding="utf-8"))


def mean(rows, key):
    values = [r[key] for r in rows.values() if r[key] is not None]
    return sum(values) / len(values)


print("| Pipeline | Context Precision | Context Recall |")
print("|---|---|---|")
for name, rows in results.items():
    print(f"| {name} | {mean(rows, 'precision'):.3f} | {mean(rows, 'recall'):.3f} |")