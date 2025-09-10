import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# Assume the dataset is in a JSON file named 'dataset.json'
# Load the dataset
with open('/root/autodl-tmp/result/3000_GLM_MixATIS.json', 'r') as f:
    data = json.load(f)

# Split into train and eval sets
train_data, eval_data = train_test_split(data, test_size=0.2, random_state=42)

# Define a custom dataset class
class IntentSlotDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sentence = item['sentence']
        
        # Format the target output: intentions with explanations and slots
        intentions = []
        for intent, explanation in item['intention'].items():
            intentions.append(f"{intent}: {explanation}")
        intentions_str = " ; ".join(intentions)
        
        slots_str = " ; ".join([f"{k}={','.join(v) if isinstance(v, list) else v}" for k, v in item['slots'].items()])
        
        target = f"intentions: {intentions_str} slots: {slots_str}"
        
        # Tokenize input and target
        input_encoding = self.tokenizer.encode_plus(
            f"extract intent and slots: {sentence}",
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        target_encoding = self.tokenizer.encode_plus(
            target,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': target_encoding['input_ids'].squeeze()
        }

# Function to parse generated output into intents and slots
def parse_output(output_text):
    intents = {}
    slots = {}
    if 'intentions:' in output_text and 'slots:' in output_text:
        intentions_part = output_text.split('intentions:')[1].split('slots:')[0].strip()
        slots_part = output_text.split('slots:')[1].strip()
        
        for intent_exp in intentions_part.split(' ; '):
            if ':' in intent_exp:
                intent, exp = intent_exp.split(':', 1)
                intents[intent.strip()] = exp.strip()
        
        for slot in slots_part.split(' ; '):
            if '=' in slot:
                k, v = slot.split('=', 1)
                slots[k.strip()] = v.strip().split(',')
    
    return intents, slots

# Function to compute metrics
def compute_metrics(generated_texts, references):
    intent_accs = []
    joint_accs = []
    slot_preds = []
    slot_labels = []
    
    for gen, ref in zip(generated_texts, references):
        gen_intents, gen_slots = parse_output(gen)
        ref_intents = list(ref['intention'].keys())
        ref_slots = ref['slots']
        
        # Intent accuracy: exact match on intent set
        intent_match = set(gen_intents.keys()) == set(ref_intents)
        intent_accs.append(1 if intent_match else 0)
        
        # Slot F1: treat as multi-label
        all_slots = set(ref_slots.keys()).union(set(gen_slots.keys()))
        pred_labels = [1 if slot in gen_slots else 0 for slot in all_slots]
        true_labels = [1 if slot in ref_slots else 0 for slot in all_slots]
        slot_preds.extend(pred_labels)
        slot_labels.extend(true_labels)
        
        # For slot values, but simplify to presence for F1
        # Joint acc: both intents and slots exact match
        slots_match = all(k in gen_slots and sorted(gen_slots[k]) == sorted(ref_slots[k]) for k in ref_slots)
        joint_accs.append(1 if intent_match and slots_match else 0)
    
    intent_acc = np.mean(intent_accs)
    joint_acc = np.mean(joint_accs)
    slot_f1 = f1_score(slot_labels, slot_preds, average='micro')
    
    return intent_acc, joint_acc, slot_f1

# Training function with visualization
def train_model(epochs=15, batch_size=8, lr=2e-5):
    # Use RTX 4090 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load tokenizer and model from local directory
    tokenizer = T5Tokenizer.from_pretrained('/root/autodl-tmp/code/experiment/model/T5-base')
    model = T5ForConditionalGeneration.from_pretrained('/root/autodl-tmp/code/experiment/model/T5-base').to(device)
    
    train_dataset = IntentSlotDataset(train_data, tokenizer)
    eval_dataset = IntentSlotDataset(eval_data, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size)
    
    optimizer = AdamW(model.parameters(), lr=lr)
    
    train_losses = []
    eval_metrics = {'intent_acc': [], 'joint_acc': [], 'slot_f1': []}
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} Training"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        print(f"Epoch {epoch+1} Train Loss: {avg_train_loss}")
        
        # Evaluation
        model.eval()
        generated_texts = []
        references = eval_data  # Use eval_data for references
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc=f"Epoch {epoch+1}/{epochs} Evaluation"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=512)
                gens = [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
                generated_texts.extend(gens)
        
        intent_acc, joint_acc, slot_f1 = compute_metrics(generated_texts, references)
        eval_metrics['intent_acc'].append(intent_acc)
        eval_metrics['joint_acc'].append(joint_acc)
        eval_metrics['slot_f1'].append(slot_f1)
        
        print(f"Epoch {epoch+1} Eval Metrics - Intent Acc: {intent_acc}, Joint Acc: {joint_acc}, Slot F1: {slot_f1}")
        
        # Visualization
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(range(1, epoch+2), train_losses, label='Train Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, epoch+2), eval_metrics['intent_acc'], label='Intent Acc')
        plt.plot(range(1, epoch+2), eval_metrics['joint_acc'], label='Joint Acc')
        plt.plot(range(1, epoch+2), eval_metrics['slot_f1'], label='Slot F1')
        plt.xlabel('Epoch')
        plt.ylabel('Metric')
        plt.title('Evaluation Metrics')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f'progress_epoch_{epoch+1}.png')
        plt.show()  # This will display in Jupyter or if matplotlib backend allows; otherwise, check saved PNG
        
    # Save the model
    model.save_pretrained('/root/autodl-tmp/code/experiment/model/t5_atis')
    tokenizer.save_pretrained('/root/autodl-tmp/code/experiment/model/t5_atis')

# Run training
train_model(epochs=5, batch_size=8, lr=5e-5)