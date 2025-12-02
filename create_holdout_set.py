"""
Create the 3000-example HANS holdout set that was used during evaluation.
This uses the same random seed (42) to ensure we get the exact same 3000 examples.
"""
import json
import random

print("Loading full HANS evaluation set...")
hans_eval_full = []
with open('hans/heuristics_evaluation_set.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        # Convert HANS format to our standard format
        hans_eval_full.append({
            'premise': data['sentence1'],
            'hypothesis': data['sentence2'],
            'label': 0 if data['gold_label'] == 'entailment' else 2,
            'heuristic': data['heuristic'],
            'subcase': data['subcase']
        })

print(f"Total HANS evaluation examples: {len(hans_eval_full)}")

# Sample 3000 examples using the same random seed as validation.py
random.seed(42)
holdout_samples = random.sample(hans_eval_full, 3000)

# Save the holdout set
output_file = 'hans_holdout_eval.jsonl'
with open(output_file, 'w') as f:
    for example in holdout_samples:
        f.write(json.dumps(example) + '\n')

print(f"\n✓ Saved 3000 holdout examples to: {output_file}")
print("This matches the random sample used in validation.py (seed=42)")
