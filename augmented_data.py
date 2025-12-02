import json
from datasets import load_dataset
import random

def augmented_dataset():
    snli = load_dataset('snli',split='train')
    #For SNLI only include examples with label - =1
    snli = snli.filter(lambda ex: ex['label'] != -1)
    # Load HANS dataset explicitly from local jsonl files
    hans = load_dataset('json', data_files={
        'train': 'hans/heuristics_train_set.jsonl',
        'validation': 'hans/heuristics_evaluation_set.jsonl'
    })
    #Use some HANS data for training for augmentation
    hans_train = hans['train']
    #Create a holdout set from HANS for evaluation
    hans_holdout = hans['validation']

    print(f"SNLI train : {len(snli)} examples")
    print(f"HANS train : {len(hans_train)} examples")
    print(f"HANS holdout : {len(hans_holdout)} examples")

    examples_total = 10000
    snli_pct = 0.70 
    hans_pct = 0.30 
    
    snli_cnt = int(examples_total * snli_pct)
    hans_cnt = int(examples_total * hans_pct)
    
    snli_cnt = min(snli_cnt, len(snli))
    hans_cnt = min(hans_cnt, len(hans_train))
    
    print(f"\nCreating augmented dataset:")
    print(f"  Target: {examples_total} total examples")
    print(f"  SNLI: {snli_cnt} examples ({snli_pct*100:.1f}%)")
    print(f"  HANS: {hans_cnt} examples ({hans_pct*100:.1f}%)")
    
    snli_idxs = random.sample(range(len(snli)), snli_cnt)
    snli_samples = snli.select(snli_idxs)
    hans_idxs = random.sample(range(len(hans_train)), hans_cnt)
    hans_samples = hans_train.select(hans_idxs)

    augmented_data = []
    
    for example in snli_samples:
        augmented_data.append({
            'premise': example['premise'],
            'hypothesis': example['hypothesis'],
            'label': example['label'],
            'source': 'snli'
        })
    
    # HANS dataset has two labels SNLI has 3 create mapping equivalent
    map_label = {'entailment': 0, 'non-entailment': 2, 'neutral': 1}
    
    
    for example in hans_samples:
        hans_label = example['gold_label']
        if isinstance(hans_label, str):
            label = map_label[hans_label]
        else:
            label = hans_label
        augmented_data.append({
            'premise': example['sentence1'],
            'hypothesis': example['sentence2'],
            'label': label,
            'source': 'hans',
            'heuristic': example['heuristic'],
            'subcase': example['subcase']
        })
    
    
    random.shuffle(augmented_data)
    print(f"Total augmented training examples: {len(augmented_data)}")

    #Save created augmented data
    print(f"\nSaving augmented training data...")
    with open('augmented_train_70_30_10k.jsonl', 'w') as f:
        for example in augmented_data:
            f.write(json.dumps(example) + '\n')

    
    print(f"\nSaving HANS holdout evaluation data...")
    hans_val_data = []
    # Get 3000 examples from hans_holdout for evaluation
    hans_holdout_ct = int(0.3*examples_total) #3000
    hans_holdout = hans_holdout.shuffle(seed=42).select(range(hans_holdout_ct))
    for example in hans_holdout:
        hans_label = example['gold_label']
        if isinstance(hans_label, str):
            label = map_label[hans_label]
        else:
            label = hans_label
        hans_val_data.append({
            'premise': example['sentence1'],
            'hypothesis': example['sentence2'],
            'label': label,
            'source': 'hans',
            'heuristic': example['heuristic'],
            'subcase': example['subcase']
        })
    with open('hans_val.jsonl', 'w') as f:
        for example in hans_val_data:
            f.write(json.dumps(example) + '\n')

    print(f"\nDone!")
    print(f"   - Augmented training: augmented_train_70_30_10k.jsonl ({len(augmented_data)} examples)")
    print(f"   - HANS validation hold-out: hans_val.jsonl ({len(hans_val_data)} examples)")
    print(f"\n   Training split: {snli_cnt} SNLI + {hans_cnt} HANS = {len(augmented_data)} total")
        
    return augmented_data, hans_val_data

if __name__ == "__main__":
    random.seed(42)  
    augmented_dataset()