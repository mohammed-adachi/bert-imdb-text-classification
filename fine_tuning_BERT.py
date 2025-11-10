
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

data=load_dataset("imdb")
data

tokenizer=AutoTokenizer.from_pretrained("bert-base-cased")
model=AutoModelForSequenceClassification.from_pretrained("bert-base-cased",    num_labels=2 )
def tokenizerDef(example):
    return tokenizer(example["text"],padding="max_length",truncation=True)

token_data=data.map(tokenizerDef,batched=True)

token_data=token_data.remove_columns(["text"])
token_data=token_data.rename_column("label", "labels")

token_data.set_format("torch")

train_dataset=token_data["train"]
test_dataset=token_data["test"]

model=AutoModelForSequenceClassification.from_pretrained("bert-base-cased",num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",  # Correction ici
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch", # Assurez-vous que save_strategy correspond à eval_strategy
    load_best_model_at_end=True # Recommandé lorsque vous évaluez à chaque époque
)

trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizerDef
)

trainer.train()
result=trainer.evaluate()
print("result",result)