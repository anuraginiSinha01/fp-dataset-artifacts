"""
Show examples from ALL HANS subcases where the model failed
"""

import json
from collections import defaultdict

# Read predictions
with open('hans_eval/eval_predictions.jsonl', 'r') as f:
    predictions = [json.loads(line) for line in f]

# Group errors by subcase
errors_by_subcase = defaultdict(list)

for pred in predictions:
    pred_label = 'entailment' if pred['predicted_label'] == 0 else 'non-entailment'
    true_label = pred['gold_label']
    
    if pred_label != true_label:
        subcase = pred.get('subcase', 'unknown')
        errors_by_subcase[subcase].append({
            'premise': pred['premise'],
            'hypothesis': pred['hypothesis'],
            'true_label': true_label,
            'predicted': pred_label,
            'heuristic': pred.get('heuristic', 'unknown'),
            'scores': pred.get('predicted_scores', [])
        })

# Print header
print("=" * 120)
print("ALL HANS SUBCASES - ERROR EXAMPLES")
print("=" * 120)
print(f"\nTotal unique subcases with errors: {len(errors_by_subcase)}\n")

# Sort subcases alphabetically and show examples
for subcase in sorted(errors_by_subcase.keys()):
    errors = errors_by_subcase[subcase]
    
    print("\n" + "=" * 120)
    print(f"SUBCASE: {subcase}")
    print(f"Heuristic: {errors[0]['heuristic']}")
    print(f"Total errors: {len(errors)}")
    print("=" * 120)
    
    # Show first 3 examples from this subcase
    for i, error in enumerate(errors[:3], 1):
        print(f"\nExample {i}:")
        print(f"  Premise:         '{error['premise']}'")
        print(f"  Hypothesis:      '{error['hypothesis']}'")
        print(f"  ✓ Correct:       {error['true_label'].upper()}")
        print(f"  ✗ Model said:    {error['predicted'].upper()}")
        
        if len(error['scores']) >= 3:
            print(f"  Confidence:      Entailment={error['scores'][0]:.2f}, "
                  f"Neutral={error['scores'][1]:.2f}, "
                  f"Contradiction={error['scores'][2]:.2f}")
    
    print("-" * 120)

# Summary statistics
print("\n\n" + "=" * 120)
print("SUMMARY: ERROR COUNT BY SUBCASE (sorted by error count)")
print("=" * 120)

# Sort by number of errors
subcase_counts = [(subcase, len(errors), errors[0]['heuristic']) 
                  for subcase, errors in errors_by_subcase.items()]
subcase_counts.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'Rank':<6} {'Subcase':<40} {'Errors':<10} {'Heuristic':<20}")
print("-" * 120)

for rank, (subcase, count, heuristic) in enumerate(subcase_counts, 1):
    print(f"{rank:<6} {subcase:<40} {count:<10} {heuristic:<20}")

print("\n" + "=" * 120)
