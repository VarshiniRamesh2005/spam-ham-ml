# spam_ham_distilbert.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import numpy as np

# ---------------------------
# Dataset (40 messages: 20 Spam, 20 Ham)
# ---------------------------
texts = [
    "Win a free mobile now","Claim your cash prize","Congratulations you won",
    "Free recharge offer","Limited time prize","You won a lottery prize",
    "Get free coupons now","Congratulations, claim reward","Limited offer just today",
    "Earn money from home","Free entry in competition","You have won a gift card",
    "Click here to claim reward","Exclusive deal for you","You are selected for cash prize",
    "Hurry up! Claim your prize","Free subscription available","Get rich quickly now",
    "Congratulations, free voucher","Win big prizes today",
    "Meeting at 10 AM","Lets have lunch today","Project discussion tomorrow",
    "Call me when free","Family dinner tonight","Dinner at my place",
    "Team meeting at 3 PM","Can we meet tomorrow?","Assignment submission on Monday",
    "See you at the gym","Don't forget the groceries","Pick up the documents",
    "Let's go for a walk","Movie night tonight","Doctor appointment at 5 PM",
    "Send me the report","Lunch with colleagues","Birthday party on Saturday",
    "Meeting rescheduled to Friday","Call your mom tonight"
]

labels = [
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,   # Spam=1
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0    # Ham=0
]

# ---------------------------
# Dataset class for PyTorch
# ---------------------------
class SMSDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label)
        return item

# ---------------------------
# Tokenizer and Dataset
# ---------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
dataset = SMSDataset(texts, labels, tokenizer)
    
# ---------------------------
# Model
# ---------------------------
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=2
)

# ---------------------------
# Trainer
# ---------------------------
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=5,
    per_device_train_batch_size=8,
    logging_steps=5,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_dir='./logs',
    no_cuda=False if torch.cuda.is_available() else True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# ---------------------------
# Fine-tune the model
# ---------------------------
print("Fine-tuning the model...")
trainer.train()

# ---------------------------
# Test on the same 40 messages
# ---------------------------
print("\n=== Testing Fine-Tuned Model ===")
model.eval()
correct = 0

for text, label in zip(texts, labels):
    inputs = tokenizer(text, truncation=True, padding='max_length', max_length=64, return_tensors='pt')
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item()
    print(f"Message: {text}")
    print(f"Prediction: {'Spam' if pred==1 else 'Ham'} | Confidence: {confidence:.2f} | True Label: {'Spam' if label==1 else 'Ham'}\n")
    if pred == label:
        correct += 1

accuracy = correct / len(texts) * 100
print(f"Fine-Tuned Model Accuracy on 40 messages: {accuracy:.2f}%")

# ---------------------------
# Interactive testing
# ---------------------------
print("\n=== Test Your Own Messages ===")
print("Type 'exit' to quit")

while True:
    new_text = input("Enter a message: ")
    if new_text.lower() == 'exit':
        break
    inputs = tokenizer(new_text, truncation=True, padding='max_length', max_length=64, return_tensors='pt')
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item()
    print(f"Prediction: {'Spam' if pred==1 else 'Ham'} | Confidence: {confidence:.2f}\n")
