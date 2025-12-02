#After training evalaute the model on HANS unseen set
import json
import torch 
from torch.utils.data import Dataset, DataLoader
from transformers import ElectraForSequenceClassification, ElectraTokenizer
from collections import defaultdict
import random

class HANSDataset(Dataset):
    def __init__(self, filepath, tokenizer, sample_size = 3000,max_length=128):
        self.samples = []
        with open(filepath, 'r') as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.tokenizer = tokenizer
        if sample_size < len(self.samples):
            random.seed(42)
            self.samples = random.sample(self.samples, sample_size)
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        encoding = self.tokenizer(
            sample['premise'],
            sample['hypothesis'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
         
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(sample['label'], dtype=torch.long),
            'heuristic': sample.get('heuristic', 'unknown'),
            'subcase': sample.get('subcase', 'unknown')
        }
    
def model_val(model_path, val_file='hans_holdout_eval.jsonl', sample_size=3000): 
    print ("Loading model from", model_path)
    model = ElectraForSequenceClassification.from_pretrained(model_path, num_labels=3)
    tokenizer = ElectraTokenizer.from_pretrained(model_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model.to(device)
    model.eval()
    print(f"Loading HANS validation dataset from {val_file}...")
    eval_dataset = HANSDataset(val_file, tokenizer, sample_size=sample_size)
    eval_loader = DataLoader(eval_dataset, batch_size=16, shuffle=False)
    print(f"Evaluating on {len(eval_dataset)} examples...")
    

    correct = 0
    total = 0
    predictions_list = []
    heuristic_stats = defaultdict(lambda: {'correct':0, 'total':0})
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)
            for i in range(len(preds)):
                heuristic = batch['heuristic'][i]
                correct_pred = (preds[i] == labels[i]).item()
                heuristic_stats[heuristic]['total'] += 1
                if correct_pred:
                    heuristic_stats[heuristic]['correct'] += 1
                predictions_list.append({
                    'premise': eval_dataset.samples[total - labels.size(0) + i]['premise'],
                    'hypothesis': eval_dataset.samples[total - labels.size(0) + i]['hypothesis'],
                    'heuristic': heuristic,
                    'subcase': batch['subcase'][i],
                    'correct_label': labels[i].item(),
                    'predicted_label': preds[i].item(),
                    'correct': correct_pred
                })
    # Calculate accuracy
    accuracy = 100 * correct / total
    
    # Print results
    print("\n" + "=" * 80)
    print(f"OVERALL ACCURACY: {accuracy:.2f}% ({correct}/{total})")
    print("=" * 80)
    
    # Print result by heuristic breakdown
    print("\nAccuracy by Heuristic:")
    print("-" * 80)
    print(f"{'Heuristic':<25} {'Accuracy':<15} {'Correct/Total'}")
    print("-" * 80)
    
    for heuristic, stats in sorted(heuristic_stats.items()):
        h_acc = 100 * stats['correct'] / stats['total']
        print(f"{heuristic:<25} {h_acc:>6.2f}%        {stats['correct']}/{stats['total']}")
    
    print("=" * 80)
    
    # Save predictions
    output_file = f'{model_path.replace("/", "_")}_hans_predictions.jsonl'
    with open(output_file, 'w') as f:
        for pred in predictions_list:
            f.write(json.dumps(pred) + '\n')
    
    print(f"\nPredictions saved to: {output_file}")
    
    return accuracy, heuristic_stats

def compare_to_baseline():
    print("\n" + "=" * 80)
    print("COMPARISON: BASELINE vs AUGMENTED DATASET")
    print("=" * 80)
    
    # Evaluate baseline
    print("\n1. Baseline Model (SNLI only):")
    baseline_acc, baseline_stats = model_eval('trained_model')
    
    # Evaluate augmented dataset
    print("\n2. Augmented Model (70% SNLI + 30% HANS, 10k total):")
    augmented_acc, augmented_stats = model_eval('models/augmented_70_30_10k')
    
    improvement = augmented_acc - baseline_acc
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Baseline accuracy:    {baseline_acc:.2f}%")
    print(f"Augmented accuracy:   {augmented_acc:.2f}%")
    print(f"Improvement:          {improvement:+.2f} percentage points")
    print("=" * 80)
    
    # Improvement per each heuristic
    print("\nImprovement by Heuristic:")
    print("-" * 80)
    print(f"{'Heuristic':<25} {'Baseline':<12} {'Augmented':<12} {'Change'}")
    print("-" * 80)
    for heuristic in baseline_stats.keys():
        b_acc = 100 * baseline_stats[heuristic]['correct'] / baseline_stats[heuristic]['total']
        a_acc = 100 * augmented_stats[heuristic]['correct'] / augmented_stats[heuristic]['total']
        change = a_acc - b_acc
        
        print(f"{heuristic:<25} {b_acc:>6.2f}%      {a_acc:>6.2f}%      {change:+6.2f}%")
    
    print("=" * 80)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        compare_to_baseline()
    elif len(sys.argv) > 1 and sys.argv[1] == 'full':
        # Evaluate on full 27k validation set
        print("\nEvaluating on FULL HANS validation set (27,000 examples)...")
        model_val('models/augmented_70_30_10k', val_file='hans_validation_full.jsonl', sample_size=30000)
    elif len(sys.argv) > 1 and sys.argv[1] == 'baseline':
        # Evaluate SNLI-only baseline on completely unseen HANS
        print("\nEvaluating SNLI-only baseline on completely unseen HANS...")
        model_val('models/snli_only_baseline', val_file='hans_val_no_training.jsonl', sample_size=30000)
    else:
        
        model_val('models/augmented_70_30_10k')