"""
Create a HANS validation file excluding BOTH:
1. The 3k holdout examples
2. The 3k HANS training examples used in augmented training
This ensures completely unseen data for the SNLI-only baseline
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

# Load HANS training data (3k examples used in augmented training)
print("Loading HANS training examples to exclude...")
hans_train = []
with open('hans/heuristics_train_set.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        hans_train.append({
            'premise': data['sentence1'],
            'hypothesis': data['sentence2']
        })

print(f"HANS training examples: {len(hans_train)}")

# Load the 3000 holdout examples to exclude them
print("Loading holdout subset (3000 examples)...")
holdout_set = []
with open('hans_holdout_eval.jsonl', 'r') as f:
    for line in f:
        holdout_set.append(json.loads(line))

print(f"Holdout examples: {len(holdout_set)}")

# Create sets of (premise, hypothesis) tuples for fast lookup
hans_train_pairs = {(ex['premise'], ex['hypothesis']) for ex in hans_train}
holdout_pairs = {(ex['premise'], ex['hypothesis']) for ex in holdout_set}

# Filter out BOTH training and holdout examples
remaining_examples = []
for example in hans_eval_full:
    pair = (example['premise'], example['hypothesis'])
    if pair not in hans_train_pairs and pair not in holdout_pairs:
        remaining_examples.append(example)

print(f"Remaining validation examples: {len(remaining_examples)}")

# Save the remaining examples
output_file = 'hans_val_no_training.jsonl'
with open(output_file, 'w') as f:
    for example in remaining_examples:
        f.write(json.dumps(example) + '\n')

print(f"\n✓ Saved {len(remaining_examples)} validation examples to: {output_file}")
print(f"\nBreakdown:")
print(f"  Total HANS eval set:        {len(hans_eval_full)}")
print(f"  HANS training (excluded):   {len(hans_train)}")
print(f"  Holdout (excluded):         {len(holdout_set)}")
print(f"  Remaining validation:       {len(remaining_examples)}")
print(f"\nThis validation set is completely unseen by both models!")