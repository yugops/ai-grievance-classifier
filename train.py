import os
import json
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score


def main():

    dataset = load_dataset("json", data_files="data/grievances.json")["train"]

    all_categories = sorted(
        list(set(example["assistant"]["category"] for example in dataset))
    )

    all_priorities = sorted(
        list(set(example["assistant"]["priority"] for example in dataset))
    )

    category_map = {cat: idx for idx, cat in enumerate(all_categories)}
    priority_map = {pri: idx for idx, pri in enumerate(all_priorities)}

    print("\n✅ Detected Categories:")
    for k, v in category_map.items():
        print(f"{v} -> {k}")

    print("\n✅ Detected Priorities:")
    for k, v in priority_map.items():
        print(f"{v} -> {k}")


    def preprocess(example):
        text = example["user"]
        if text.startswith("Complaint:"):
            text = text.replace("Complaint:", "").strip()
        return {
            "complaint_text": text,
            "category": category_map[example["assistant"]["category"]],
            "priority": priority_map[example["assistant"]["priority"]],
        }

    dataset = dataset.map(
        preprocess,
        remove_columns=dataset.column_names,
        num_proc=4
    )

    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = dataset["train"]
    val_dataset = dataset["test"]

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(example):
        return tokenizer(
            example["complaint_text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)

    train_dataset.set_format("torch")
    val_dataset.set_format("torch")


    class MultiTaskModel(nn.Module):
        def __init__(self, base_model, num_cat, num_pri):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base_model)
            hidden_size = self.encoder.config.hidden_size

            self.dropout = nn.Dropout(0.3)
            self.category_classifier = nn.Linear(hidden_size, num_cat)
            self.priority_classifier = nn.Linear(hidden_size, num_pri)

        def forward(self, input_ids, attention_mask,
                    category=None, priority=None, **kwargs):

            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            pooled_output = outputs.last_hidden_state[:, 0]
            pooled_output = self.dropout(pooled_output)

            cat_logits = self.category_classifier(pooled_output)
            pri_logits = self.priority_classifier(pooled_output)

            loss = None
            if category is not None and priority is not None:
                loss_fct = nn.CrossEntropyLoss()
                cat_loss = loss_fct(cat_logits, category)
                pri_loss = loss_fct(pri_logits, priority)
                loss = cat_loss + pri_loss

            return {
                "loss": loss,
                "cat_logits": cat_logits,
                "pri_logits": pri_logits
            }

    model = MultiTaskModel(
        model_name,
        len(category_map),
        len(priority_map)
    )

 
    class MultiTaskTrainer(Trainer):

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            category = inputs.pop("category")
            priority = inputs.pop("priority")
            outputs = model(**inputs, category=category, priority=priority)
            loss = outputs["loss"]
            return (loss, outputs) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)

            category = inputs.pop("category")
            priority = inputs.pop("priority")

            with torch.no_grad():
                outputs = model(**inputs, category=category, priority=priority)

            loss = outputs["loss"]


            cat_logits = outputs["cat_logits"]  
            pri_logits = outputs["pri_logits"]   

            
            num_cat = cat_logits.shape[1]
            num_pri = pri_logits.shape[1]
            max_width = max(num_cat, num_pri)

            def pad_logits(t, width):
                if t.shape[1] < width:
                    pad = torch.full(
                        (t.shape[0], width - t.shape[1]),
                        -1e9, device=t.device
                    )
                    return torch.cat([t, pad], dim=1)
                return t

            cat_padded = pad_logits(cat_logits, max_width)  # (batch, max_width)
            pri_padded = pad_logits(pri_logits, max_width)  # (batch, max_width)

            # Stack: (2, batch, max_width) → transpose → (batch, 2, max_width)
            combined_logits = torch.stack([cat_padded, pri_padded], dim=1)

            # Labels: stack as (batch, 2) tensor
            combined_labels = torch.stack([category, priority], dim=1)

            return loss, combined_logits, combined_labels

    # ---------------------------
    # Metrics
    # ---------------------------
    def compute_metrics(eval_pred):
        # combined_logits: (N, 2, max_width)
        # combined_labels: (N, 2)
        combined_logits, combined_labels = eval_pred.predictions, eval_pred.label_ids

        cat_logits = combined_logits[:, 0, :len(category_map)]
        pri_logits = combined_logits[:, 1, :len(priority_map)]

        cat_labels = combined_labels[:, 0]
        pri_labels = combined_labels[:, 1]

        cat_preds = np.argmax(cat_logits, axis=-1)
        pri_preds = np.argmax(pri_logits, axis=-1)

        return {
            "category_accuracy": accuracy_score(cat_labels, cat_preds),
            "priority_accuracy": accuracy_score(pri_labels, pri_preds),
        }

    # ---------------------------
    # Training Arguments
    # ---------------------------
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir="./logs",
        load_best_model_at_end=True,
        metric_for_best_model="category_accuracy",
        fp16=torch.cuda.is_available()
    )

    trainer = MultiTaskTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # ---------------------------
    # Save
    # ---------------------------
    SAVE_PATH = "./grievance_multitask_model"

    model.encoder.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)

    torch.save(model.category_classifier.state_dict(),
               os.path.join(SAVE_PATH, "category_classifier.pt"))
    torch.save(model.priority_classifier.state_dict(),
               os.path.join(SAVE_PATH, "priority_classifier.pt"))

    with open(os.path.join(SAVE_PATH, "label_maps.json"), "w") as f:
        json.dump({
            "category_map": category_map,
            "priority_map": priority_map
        }, f, indent=2)

    print("\n✅ Multi-task model saved at:", os.path.abspath(SAVE_PATH))


if __name__ == "__main__":
    main()