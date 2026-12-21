"""Recompute metrics from the published aggregates. No network or API keys."""
import json
from pathlib import Path


def summarize(data):
    reading = data["reading"]
    total = reading["em_total"]
    baseline = reading["free_generation"][0]["exact"]
    print("Reading comprehension | exact match")
    for row in reading["free_generation"]:
        change = row["exact"] - baseline
        if change != row.get("gained", 0) - row.get("lost", 0):
            raise ValueError(f"Inconsistent counts for {row['name']}")
        print(f"{row['name']:6} {row['exact']}/{total}  {row['exact']/total:.2%}  {change:+d}")

    places = data["places"]
    sizes = places["group_sizes"]
    print("\nPlaces | training loss, passes, repeated to length limit")
    for row in places["checkpoints"]:
        counts = row["passes"]
        passed = sum(counts)
        if any(not 0 <= n <= size for n, size in zip(counts, sizes, strict=True)):
            raise ValueError("Invalid group counts")
        if not 0 <= row["loops"] <= sum(sizes) - passed:
            raise ValueError("Invalid loop count")
        print(f"Step {row['step']:2d}  {row['loss']:.4f}  {passed}/{sum(sizes)}  {row['loops']}")

    labels = data["places"]["checkpoints"][-1]
    return labels["loops"] / sum(sizes)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "results" / "summary.json"
    rate = summarize(json.loads(path.read_text(encoding="utf-8")))
    print(f"Last checkpoint repetition rate: {rate:.1%}")
