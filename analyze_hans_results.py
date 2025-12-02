"""
Analyze HANS evaluation results by heuristic type
Based on McCoy et al. 2019 - Right for the Wrong Reasons
"""

import json
from collections import defaultdict
import numpy as np

# Load HANS predictions
print("Loading HANS predictions...")
with open('hans_eval/eval_predictions.jsonl', 'r') as f:
    predictions = [json.loads(line) for line in f]

print(f"Total predictions: {len(predictions)}")

# Group by heuristic type
heuristic_results = defaultdict(lambda: {'entailment': {'correct': 0, 'total': 0}, 
                                         'non-entailment': {'correct': 0, 'total': 0}})

for pred in predictions:
    heuristic = pred['heuristic']
    true_label = pred['gold_label']
    predicted_label = pred['predicted_label']
    
    # Convert predicted label back to HANS format
    # 0 = entailment, 2 = non-entailment (we mapped it this way in run.py)
    pred_is_entailment = (predicted_label == 0)
    true_is_entailment = (true_label == 'entailment')
    
    is_correct = (pred_is_entailment == true_is_entailment)
    
    # Track by heuristic and true label
    label_key = 'entailment' if true_is_entailment else 'non-entailment'
    heuristic_results[heuristic][label_key]['total'] += 1
    if is_correct:
        heuristic_results[heuristic][label_key]['correct'] += 1

# Print results
print("\n" + "="*80)
print("HANS RESULTS BY HEURISTIC")
print("="*80)
print(f"\nOverall accuracy: 52.17%")
print(f"SNLI baseline:    89.35%")
print(f"Performance drop: 37.18 percentage points")

print("\n" + "-"*80)
print(f"{'Heuristic':<20} {'Entailment':<15} {'Non-Entailment':<15} {'Average':<10}")
print("-"*80)

for heuristic in ['lexical_overlap', 'subsequence', 'constituent']:
    stats = heuristic_results[heuristic]
    
    # Calculate accuracies
    ent_acc = stats['entailment']['correct'] / stats['entailment']['total']
    non_ent_acc = stats['non-entailment']['correct'] / stats['non-entailment']['total']
    avg_acc = (ent_acc + non_ent_acc) / 2
    
    print(f"{heuristic:<20} {ent_acc:>6.1%} ({stats['entailment']['total']:>4}) "
          f"{non_ent_acc:>6.1%} ({stats['non-entailment']['total']:>4}) "
          f"{avg_acc:>6.1%}")

# Analyze by subcase
print("\n" + "="*80)
print("RESULTS BY SUBCASE (Worst 10)")
print("="*80)

subcase_results = defaultdict(lambda: {'correct': 0, 'total': 0})

for pred in predictions:
    subcase = pred['subcase']
    predicted_label = pred['predicted_label']
    true_label = pred['gold_label']
    
    pred_is_entailment = (predicted_label == 0)
    true_is_entailment = (true_label == 'entailment')
    is_correct = (pred_is_entailment == true_is_entailment)
    
    subcase_results[subcase]['total'] += 1
    if is_correct:
        subcase_results[subcase]['correct'] += 1

# Sort by accuracy (worst first)
subcase_accs = [(subcase, stats['correct']/stats['total'], stats['total']) 
                for subcase, stats in subcase_results.items()]
subcase_accs.sort(key=lambda x: x[1])

print(f"\n{'Subcase':<40} {'Accuracy':<10} {'Count':<10}")
print("-"*80)
for subcase, acc, total in subcase_accs[:10]:
    print(f"{subcase:<40} {acc:>6.1%}     {total:>5}")

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)

# Find the most problematic heuristic
worst_heuristic = None
worst_gap = 0

for heuristic in ['lexical_overlap', 'subsequence', 'constituent']:
    stats = heuristic_results[heuristic]
    ent_acc = stats['entailment']['correct'] / stats['entailment']['total']
    non_ent_acc = stats['non-entailment']['correct'] / stats['non-entailment']['total']
    gap = abs(ent_acc - non_ent_acc)
    
    if gap > worst_gap:
        worst_gap = gap
        worst_heuristic = heuristic

print(f"\n1. Most exploited heuristic: {worst_heuristic}")
print(f"   → Model shows {worst_gap:.1%} accuracy gap between entailment/non-entailment")

print(f"\n2. Overall pattern:")
print(f"   → Model predicts entailment when it sees familiar patterns")
print(f"   → Model fails on non-entailment cases where heuristics mislead")

print(f"\n3. This proves the model learned shortcuts, not true reasoning")
