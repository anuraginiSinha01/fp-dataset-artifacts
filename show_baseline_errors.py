"""
Show specific examples that the SNLI-only baseline misclassified on HANS
"""
import json
from collections import defaultdict

# Load predictions
predictions = []
with open('models_snli_only_baseline_hans_predictions.jsonl', 'r') as f:
    for line in f:
        predictions.append(json.loads(line))

# Filter for errors only
errors = [p for p in predictions if not p['correct']]

print("=" * 100)
print(f"SNLI-ONLY BASELINE ERRORS ON HANS")
print("=" * 100)
print(f"\nTotal errors: {len(errors)} out of {len(predictions)} ({100*len(errors)/len(predictions):.2f}%)")

# Group errors by heuristic
errors_by_heuristic = defaultdict(list)
for error in errors:
    errors_by_heuristic[error['heuristic']].append(error)

# Show 5 examples per heuristic
for heuristic, heur_errors in sorted(errors_by_heuristic.items()):
    print("\n" + "=" * 100)
    print(f"HEURISTIC: {heuristic.upper()}")
    print(f"Errors: {len(heur_errors)}")
    print("=" * 100)
    
    for i, error in enumerate(heur_errors[:5], 1):
        label_map = {0: 'entailment', 1: 'neutral', 2: 'non-entailment'}
        
        print(f"\n{i}. Subcase: {error['subcase']}")
        print(f"   Premise:    {error['premise']}")
        print(f"   Hypothesis: {error['hypothesis']}")
        print(f"   True label:      {label_map[error['correct_label']]}")
        print(f"   Predicted label: {label_map[error['predicted_label']]}")
        print("-" * 100)
    
    if len(heur_errors) > 5:
        print(f"\n... and {len(heur_errors) - 5} more errors for this heuristic")

print("\n" + "=" * 100)
