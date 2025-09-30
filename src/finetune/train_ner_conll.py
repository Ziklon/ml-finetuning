import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import evaluate


def main():
    model_name = "bert-base-cased"
    raw = load_dataset("conll2003")

    label_list = raw["train"].features["ner_tags"].feature.names
    num_labels = len(label_list)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_and_align(examples):
        tokenized = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=i)
            label_ids = []
            prev_word = None
            for wid in word_ids:
                if wid is None:
                    label_ids.append(-100)
                elif wid != prev_word:
                    label_ids.append(label[wid])
                else:
                    label_ids.append(label[wid] if label[wid] != 0 else 0)
                prev_word = wid
            labels.append(label_ids)
        tokenized["labels"] = labels
        return tokenized

    tokenized = raw.map(tokenize_and_align, batched=True)

    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    metric = evaluate.load("seqeval")

    def compute_metrics(p):
        preds, labels = p
        preds = np.argmax(preds, axis=2)
        true_preds, true_labels = [], []
        for pred, lab in zip(preds, labels):
            cur_preds, cur_labels = [], []
            for p_i, l_i in zip(pred, lab):
                if l_i != -100:
                    cur_preds.append(label_list[p_i])
                    cur_labels.append(label_list[l_i])
            true_preds.append(cur_preds)
            true_labels.append(cur_labels)
        results = metric.compute(predictions=true_preds, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    args = TrainingArguments(
        output_dir="outputs/bert-ner-conll",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"].select(range(10000)),
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print(trainer.evaluate())


if __name__ == "__main__":
    main()