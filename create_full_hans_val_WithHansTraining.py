"""
Create a HANS validation file with ALL remaining examples (not in the 3000 sample)
This gives you the complete HANS evaluation set minus the holdout subset
"""
import json
import random

print("Loading full HANS evaluation set...")
hans_eval_full = []
with open('hans/heuristics_evaluation_set.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        # HANS uses 'sentence1' and 'sentence2', not 'premise' and 'hypothesis'
        hans_eval_full.append({
            'premise': data['sentence1'],
            'hypothesis': data['sentence2'],
            'label': 0 if data['gold_label'] == 'entailment' else 2,
            'heuristic': data['heuristic'],
            'subcase': data['subcase']
        })

print(f"Total HANS evaluation examples: {len(hans_eval_full)}")

# Load the 3000 holdout examples to exclude them
print("Loading holdout subset (3000 examples)...")
holdout_set = []
with open('hans_holdout_eval.jsonl', 'r') as f:
    for line in f:
        holdout_set.append(json.loads(line))

print(f"Holdout examples: {len(holdout_set)}")

# Create a set of (premise, hypothesis) tuples for fast lookup
holdout_pairs = {(ex['premise'], ex['hypothesis']) for ex in holdout_set}

# Filter out holdout examples
remaining_examples = []
for example in hans_eval_full:
    pair = (example['premise'], example['hypothesis'])
    if pair not in holdout_pairs:
        remaining_examples.append(example)

print(f"Remaining validation examples: {len(remaining_examples)}")

# Save the remaining examples
output_file = 'hans_validation_full.jsonl'
with open(output_file, 'w') as f:
    for example in remaining_examples:
        f.write(json.dumps(example) + '\n')

print(f"\n✓ Saved {len(remaining_examples)} validation examples to: {output_file}")
print(f"\nBreakdown:")
print(f"  Total HANS eval set:     {len(hans_eval_full)}")
print(f"  Holdout (used in eval):  {len(holdout_set)}")
print(f"  Remaining validation:    {len(remaining_examples)}")
print(f"  Expected remaining:      {30000 - 3000} (should match)")