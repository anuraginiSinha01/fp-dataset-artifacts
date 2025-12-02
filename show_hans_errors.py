"""
Analyze HANS evaluation results and show concrete examples
of where ELECTRA small model (trained on SNLI) fails
"""

import json
from collections import defaultdict

# Read the evaluation predictions
print("Loading HANS evaluation predictions...")
with open('hans_eval/eval_predictions.jsonl', 'r') as f:
    predictions = [json.loads(line) for line in f]

print(f"Loaded {len(predictions)} predictions\n")

# Analyze errors by category
errors_by_heuristic = defaultdict(list)
correct_by_heuristic = defaultdict(list)

for pred in predictions:
    # Check if prediction matches true label
    true_label = pred['gold_label']
    predicted_label = pred['predicted_label']
    
    # Convert predicted label back to HANS format
    # 0 = entailment, 2 = non-entailment (contradiction)
    pred_label_text = 'entailment' if predicted_label == 0 else 'non-entailment'
    
    is_correct = (pred_label_text == true_label)
    heuristic = pred.get('heuristic', 'unknown')
    
    example = {
        'premise': pred['premise'],
        'hypothesis': pred['hypothesis'],
        'true_label': true_label,
        'predicted': pred_label_text,
        'predicted_label_num': predicted_label,
        'subcase': pred.get('subcase', 'unknown'),
        'scores': pred.get('predicted_scores', [])
    }
    
    if is_correct:
        correct_by_heuristic[heuristic].append(example)
    else:
        errors_by_heuristic[heuristic].append(example)

# Print summary statistics
print("=" * 100)
print("ELECTRA SMALL MODEL - HANS EVALUATION RESULTS")
print("=" * 100)
print(f"\nTotal examples: {len(predictions)}")
total_errors = sum(len(v) for v in errors_by_heuristic.values())
print(f"Total errors: {total_errors}")
print(f"Accuracy: {(len(predictions) - total_errors) / len(predictions) * 100:.2f}%")

# Print breakdown by heuristic
print("\n" + "=" * 100)
print("ACCURACY BY HEURISTIC TYPE")
print("=" * 100)
print(f"{'Heuristic':<25} {'Correct':<10} {'Total':<10} {'Accuracy':<10}")
print("-" * 100)

for heuristic in sorted(set(list(errors_by_heuristic.keys()) + list(correct_by_heuristic.keys()))):
    total = len(errors_by_heuristic[heuristic]) + len(correct_by_heuristic[heuristic])
    correct = len(correct_by_heuristic[heuristic])
    accuracy = correct / total * 100 if total > 0 else 0
    print(f"{heuristic:<25} {correct:<10} {total:<10} {accuracy:<10.1f}%")

# Show concrete examples of errors
print("\n" + "=" * 100)
print("CONCRETE EXAMPLES WHERE ELECTRA SMALL MODEL FAILED")
print("=" * 100)

for heuristic in sorted(errors_by_heuristic.keys()):
    print(f"\n{'=' * 100}")
    print(f"HEURISTIC: {heuristic.upper()}")
    print(f"Total errors for this heuristic: {len(errors_by_heuristic[heuristic])} / "
          f"{len(errors_by_heuristic[heuristic]) + len(correct_by_heuristic[heuristic])}")
    print('=' * 100)
    
    # Show first 10 error examples with more detail
    for i, example in enumerate(errors_by_heuristic[heuristic][:10], 1):
        print(f"\n--- Error Example {i} ---")
        print(f"Subcase:         {example['subcase']}")
        print(f"Premise:         '{example['premise']}'")
        print(f"Hypothesis:      '{example['hypothesis']}'")
        print(f"\n✓ CORRECT label: {example['true_label'].upper()}")
        print(f"✗ MODEL said:    {example['predicted'].upper()}")
        
        # Show confidence scores
        scores = example['scores']
        if len(scores) >= 3:
            print(f"\nModel's confidence scores:")
            print(f"  Entailment:     {scores[0]:.3f}")
            print(f"  Neutral:        {scores[1]:.3f}")
            print(f"  Contradiction:  {scores[2]:.3f}")
        
        # Explain why this is wrong
        if example['true_label'] == 'non-entailment' and example['predicted'] == 'entailment':
            print(f"\n💡 Why it failed: Model saw word overlap and incorrectly predicted entailment")
            print(f"   The hypothesis contains different/opposite meaning despite shared words")
        elif example['true_label'] == 'entailment' and example['predicted'] == 'non-entailment':
            print(f"\n💡 Why it failed: Model failed to recognize valid entailment")
        
        print("-" * 100)

# Show breakdown by label
print("\n" + "=" * 100)
print("ERROR ANALYSIS BY TRUE LABEL")
print("=" * 100)

entailment_errors = []
non_entailment_errors = []

for heuristic in errors_by_heuristic:
    for error in errors_by_heuristic[heuristic]:
        if error['true_label'] == 'entailment':
            entailment_errors.append(error)
        else:
            non_entailment_errors.append(error)

print(f"\nErrors on entailment examples: {len(entailment_errors)}")
print(f"Errors on non-entailment examples: {len(non_entailment_errors)}")

# Show some examples the model got RIGHT for comparison
print("\n" + "=" * 100)
print("EXAMPLES THE MODEL GOT CORRECT (for comparison)")
print("=" * 100)

for heuristic in sorted(correct_by_heuristic.keys())[:2]:  # Just show 2 heuristics
    print(f"\n{'=' * 100}")
    print(f"HEURISTIC: {heuristic.upper()}")
    print('=' * 100)
    
    for i, example in enumerate(correct_by_heuristic[heuristic][:3], 1):
        print(f"\n--- Correct Example {i} (Subcase: {example['subcase']}) ---")
        print(f"Premise:         {example['premise']}")
        print(f"Hypothesis:      {example['hypothesis']}")
        print(f"✓ True label:    {example['true_label']}")
        print(f"✓ Predicted:     {example['predicted']} (CORRECT)")

# Summary of key findings
print("\n" + "=" * 100)
print("KEY FINDINGS")
print("=" * 100)

print(f"""
1. Overall HANS accuracy: {(len(predictions) - total_errors) / len(predictions) * 100:.2f}%
   → Compared to 89.35% on SNLI, this is a {89.35 - (len(predictions) - total_errors) / len(predictions) * 100:.1f} point drop

2. The model makes {len(non_entailment_errors)} errors on non-entailment vs {len(entailment_errors)} on entailment
   → This suggests the model has a bias toward predicting entailment

3. Error distribution by heuristic shows which linguistic patterns the model exploits

4. These results prove the model learned dataset artifacts (shortcuts) rather than 
   true semantic understanding
""")
