import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import LoraConfig, get_peft_model, TaskType


def main():
    base_model = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "v"],
    )
    model = get_peft_model(model, peft_cfg)

    data = {
        "instruction": [
            "Answer as a finance assistant: What is EBITDA?",
            "Answer as a finance assistant: Define working capital.",
            "Answer as a finance assistant: What is free cash flow?",
            "Answer as a finance assistant: Difference between revenue and profit?",
        ],
        "output": [
            "EBITDA is earnings before interest, taxes, depreciation and amortization; a proxy for operating performance.",
            "Working capital equals current assets minus current liabilities; a measure of short-term liquidity.",
            "Free cash flow is operating cash flow minus capital expenditures; cash available to investors.",
            "Revenue is total income from sales; profit is revenue minus all costs and expenses.",
        ],
    }
    ds = Dataset.from_dict(data).train_test_split(test_size=0.25, seed=42)

    max_in, max_out = 128, 96

    def preprocess(batch):
        inputs = [f"{x}\nAnswer:" for x in batch["instruction"]]
        targets = batch["output"]
        model_inputs = tokenizer(inputs, truncation=True, max_length=max_in)
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, truncation=True, max_length=max_out)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    ds_tok = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    args = Seq2SeqTrainingArguments(
        output_dir="outputs/flan-t5-small-lora",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-4,
        num_train_epochs=5,
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["test"],
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(metrics)

    # Quick generation demo
    test_prompt = "Answer as a finance assistant: What is net margin?"
    inputs = tokenizer([test_prompt + "\nAnswer:"], return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=64)
    print("Model says:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()