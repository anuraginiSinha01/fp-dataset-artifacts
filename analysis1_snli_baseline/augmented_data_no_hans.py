import json
from datasets import load_dataset
import random

def augmented_dataset():
    snli = load_dataset('snli',split='train')
    #For SNLI only include examples with label - =1
    snli = snli.filter(lambda ex: ex['label'] != -1)
    #Use some HANS data for training for augmentation


    print(f"SNLI train : {len(snli)} examples")


    examples_total = 10000
    snli_pct = 1.0

    
    snli_cnt = int(examples_total * snli_pct)
    
    snli_cnt = min(snli_cnt, len(snli))
    
    print(f"\nCreating augmented dataset:")
    print(f"  Target: {examples_total} total examples")
    print(f"  SNLI: {snli_cnt} examples ({snli_pct*100:.1f}%)")
    
    snli_idxs = random.sample(range(len(snli)), snli_cnt)
    snli_samples = snli.select(snli_idxs)

    snli_data = []
    
    for example in snli_samples:
        snli_data.append({
            'premise': example['premise'],
            'hypothesis': example['hypothesis'],
            'label': example['label'],
            'source': 'snli'
        })
    
   
    
    
    
    random.shuffle(snli_data)
    print(f"Total SNLI training examples: {len(snli_data)}")

    #Save created SNLI-only data
    print(f"\nSaving SNLI-only training data...")
    with open('snli_only_train.jsonl', 'w') as f:
        for example in snli_data:
            f.write(json.dumps(example) + '\n')


    print(f"\nDone!")
    print(f"   - SNLI-only training: snli_only_train.jsonl ({len(snli_data)} examples)")
    print(f"\n   Training: {snli_cnt} SNLI examples (100%)")
        
    return snli_data,

if __name__ == "__main__":
    random.seed(42)  
    augmented_dataset()