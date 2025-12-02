import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import ElectraForSequenceClassification, ElectraTokenizer
from torch.optim import AdamW
from tqdm import tqdm

class NLIDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_length = 128):
        self.samples = []
        with open(filepath,'r') as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.tokenizer = tokenizer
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
            'labels': torch.tensor(sample['label'], dtype=torch.long)
        }

def train_model():
    epochs = 2
    lr = 1e-5
    batch_size = 16
    max_length = 128
    model = 'google/electra-small-discriminator'
    tokenizer = ElectraTokenizer.from_pretrained(model)
    model = ElectraForSequenceClassification.from_pretrained(model, num_labels=3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model.to(device)
    print(f"Using device: {device}")
    print("Loading augmented dataset...")
    train_dataset = NLIDataset('augmented_train_70_30_10k.jsonl', tokenizer, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=lr)
    print(f"Training for {epochs} epochs with learning rate of {lr}...")
    model.train()
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0
        correct = 0
        total = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in progress_bar: 
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            _, predicted = torch.max(logits, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            progress_bar.set_postfix({'loss': epoch_loss / (total / batch_size), 'accuracy': 100 * correct / total})
        
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100 * correct / total
        print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    
    # Save model
    output_dir = 'models/augmented_70_30_10k'
    print(f"\nSaving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("Training is complete!")
    print(f"Model saved to: {output_dir}")
    
    return model, tokenizer

if __name__ == "__main__":
    train_model()
