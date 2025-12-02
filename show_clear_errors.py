"""
Show the most interesting HANS error examples
Focus on clear cases where ELECTRA-small failed
"""

import json

print("=" * 100)
print("ELECTRA SMALL MODEL - CLEAR FAILURE EXAMPLES ON HANS")
print("=" * 100)

# Read predictions
with open('hans_eval/eval_predictions.jsonl', 'r') as f:
    predictions = [json.loads(line) for line in f]

# Find interesting error patterns
print("\n\n🔴 PATTERN 1: SUBJECT/OBJECT SWAP (Lexical Overlap)")
print("=" * 100)
print("Model sees same words → incorrectly predicts ENTAILMENT")
print("But subject and object are swapped → should be NON-ENTAILMENT\n")

count = 0
for pred in predictions:
    if pred.get('subcase') == 'ln_subject/object_swap' and pred['predicted_label'] == 0 and pred['gold_label'] == 'non-entailment':
        count += 1
        if count <= 5:
            print(f"Example {count}:")
            print(f"  Premise:    '{pred['premise']}'")
            print(f"  Hypothesis: '{pred['hypothesis']}'")
            print(f"  ✓ Truth: NON-ENTAILMENT (meanings are opposite!)")
            print(f"  ✗ Model: ENTAILMENT (confidence: {pred['predicted_scores'][0]:.2f})")
            print()

print(f"Total errors of this type: {count} / 1000")

print("\n\n🔴 PATTERN 2: CONDITIONAL STATEMENTS (Constituent)")
print("=" * 100)
print("Premise says 'IF X' or 'UNLESS X' → X is not asserted")
print("But model sees the words → incorrectly predicts ENTAILMENT\n")

count = 0
for pred in predictions:
    if pred.get('subcase') == 'cn_embedded_under_if' and pred['predicted_label'] == 0 and pred['gold_label'] == 'non-entailment':
        count += 1
        if count <= 5:
            print(f"Example {count}:")
            print(f"  Premise:    '{pred['premise']}'")
            print(f"  Hypothesis: '{pred['hypothesis']}'")
            print(f"  ✓ Truth: NON-ENTAILMENT (hypothesis is in conditional, not asserted)")
            print(f"  ✗ Model: ENTAILMENT (confidence: {pred['predicted_scores'][0]:.2f})")
            print()

print(f"Total errors of this type: {count} / 1000")

print("\n\n🔴 PATTERN 3: NESTED CLAUSES (Subsequence)")
print("=" * 100)
print("Hypothesis appears as substring but adds extra meaning")
print("Model just matches words → incorrectly predicts ENTAILMENT\n")

count = 0
for pred in predictions:
    if pred.get('subcase') == 'sn_NP/S' and pred['predicted_label'] == 0 and pred['gold_label'] == 'non-entailment':
        count += 1
        if count <= 5:
            print(f"Example {count}:")
            print(f"  Premise:    '{pred['premise']}'")
            print(f"  Hypothesis: '{pred['hypothesis']}'")
            print(f"  ✓ Truth: NON-ENTAILMENT (hypothesis cuts off meaning)")
            print(f"  ✗ Model: ENTAILMENT (confidence: {pred['predicted_scores'][0]:.2f})")
            print()

print(f"Total errors of this type: {count} / 1000")

print("\n\n" + "=" * 100)
print("SUMMARY: What These Examples Prove")
print("=" * 100)
print("""
The model does NOT understand language. It learned shortcuts:

1. Subject/Object Swap Errors: Model ignores word order
   → Just matches words, doesn't understand who did what to whom
   
2. Conditional Statement Errors: Model ignores logical structure  
   → Treats "If X happens" the same as "X happened"
   
3. Nested Clause Errors: Model does superficial substring matching
   → Doesn't understand that cutting off a sentence changes meaning

These are TEXTBOOK examples of dataset artifacts!
Model achieves 89% on SNLI by exploiting these shortcuts,
but fails at 52% on HANS when shortcuts don't work.
""")
