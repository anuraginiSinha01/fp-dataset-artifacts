import json
from collections import defaultdict

def load_predictions(filepath):
    """Load predictions from a JSONL file."""
    predictions = []
    with open(filepath, 'r') as f:
        for line in f:
            predictions.append(json.loads(line))
    return predictions

def find_comparative_examples():
    """Find examples where baseline failed but augmented succeeded."""
    
    # Load predictions from both models
    baseline_preds = load_predictions('trained_model_hans_predictions.jsonl')
    augmented_preds = load_predictions('models_augmented_70_30_10k_hans_predictions.jsonl')
    
    # Create a mapping by premise-hypothesis pair
    baseline_map = {(p['premise'], p['hypothesis']): p for p in baseline_preds}
    augmented_map = {(p['premise'], p['hypothesis']): p for p in augmented_preds}
    
    # Find examples where baseline failed but augmented succeeded
    improvements = defaultdict(list)
    
    for key, aug_pred in augmented_map.items():
        base_pred = baseline_map.get(key)
        if base_pred and not base_pred['correct'] and aug_pred['correct']:
            heuristic = aug_pred['heuristic']
            improvements[heuristic].append({
                'premise': aug_pred['premise'],
                'hypothesis': aug_pred['hypothesis'],
                'correct_label': aug_pred['correct_label'],
                'baseline_prediction': base_pred['predicted_label'],
                'augmented_prediction': aug_pred['predicted_label'],
                'subcase': aug_pred['subcase']
            })
    
    return improvements

def label_to_text(label):
    """Convert numeric label to text."""
    mapping = {0: 'Entailment', 1: 'Neutral', 2: 'Non-entailment'}
    return mapping.get(label, 'Unknown')

def explain_heuristic(heuristic):
    """Explain what each heuristic is."""
    explanations = {
        'lexical_overlap': 'The hypothesis shares many words with the premise',
        'constituent': 'The hypothesis is a constituent (noun phrase, verb phrase, etc.) from the premise',
        'subsequence': 'The hypothesis is a subsequence of words from the premise'
    }
    return explanations.get(heuristic, 'Unknown heuristic')

def print_examples():
    """Print concrete examples showing reasoning improvement."""
    
    improvements = find_comparative_examples()
    
    print("\n" + "=" * 100)
    print("CONCRETE EXAMPLES: HOW AUGMENTATION IMPROVED REASONING")
    print("=" * 100)
    
    for heuristic in ['lexical_overlap', 'constituent', 'subsequence']:
        if heuristic not in improvements:
            continue
            
        examples = improvements[heuristic][:3]  # Show 3 examples per heuristic
        
        print(f"\n{'=' * 100}")
        print(f"HEURISTIC: {heuristic.upper().replace('_', ' ')}")
        print(f"{'=' * 100}")
        print(f"\n💡 What this heuristic means: {explain_heuristic(heuristic)}")
        print(f"   Baseline models incorrectly assume this pattern always indicates entailment.")
        
        for i, ex in enumerate(examples, 1):
            print(f"\n{'─' * 100}")
            print(f"Example {i} - Subcase: {ex['subcase']}")
            print(f"{'─' * 100}")
            
            print(f"\n📝 PREMISE:")
            print(f"   {ex['premise']}")
            
            print(f"\n📝 HYPOTHESIS:")
            print(f"   {ex['hypothesis']}")
            
            print(f"\n✅ CORRECT LABEL: {label_to_text(ex['correct_label'])}")
            
            print(f"\n❌ BASELINE PREDICTED: {label_to_text(ex['baseline_prediction'])}")
            print(f"   → Model fell for the {heuristic.replace('_', ' ')} trick!")
            print(f"   → It saw word/phrase overlap and incorrectly assumed entailment.")
            
            print(f"\n✅ AUGMENTED PREDICTED: {label_to_text(ex['augmented_prediction'])}")
            print(f"   → Model correctly understood the semantic/syntactic relationship.")
            print(f"   → It learned that {heuristic.replace('_', ' ')} doesn't guarantee entailment!")
    
    # Summary statistics
    print(f"\n{'=' * 100}")
    print("SUMMARY STATISTICS")
    print(f"{'=' * 100}")
    
    for heuristic, examples in improvements.items():
        print(f"\n{heuristic.upper().replace('_', ' ')}:")
        print(f"   Total cases where baseline failed but augmented succeeded: {len(examples)}")

if __name__ == "__main__":
    print_examples()
