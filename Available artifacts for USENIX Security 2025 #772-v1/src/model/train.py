# Standard library modules
import time
import json
from typing import Literal, Optional
from dataclasses import dataclass, asdict

# Third-party libraries
import torch
import pandas as pd
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
    Trainer, TrainingArguments, MistralConfig, MistralForCausalLM
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset, Dataset

# Local modules
from src.utils.tokenize import (
    process_train_targeted, process_val_targeted,
    process_train_trawling
)

# Helper base class to convert dataclasses to string-key dictionaries
class dict_pre():
    def dict(self):
        return {k: str(v) for k, v in asdict(self).items()}

# Function version for convenience
def dict(obj):
    return {k: str(v) for k, v in asdict(obj).items()}

# Basic training configuration
@dataclass
class Basic_Config_For_Training(dict_pre):
    base_model: str
    tokenizer: str
    train_data_path: str
    validation_path: str

# Model-specific training configuration
@dataclass
class Trainer_Config(dict_pre):
    prompt_template_id: int
    precision: Literal["full", "half"]
    tokenizer_padding_side: str

# Main Trainer class
class TPG_Trainer():
    def __init__(self,
                 basic_config: Basic_Config_For_Training,
                 train_args: TrainingArguments,
                 lora_config: LoraConfig,
                 trainer_config: Trainer_Config) -> None:
        self.basic_config = basic_config
        self.train_args = train_args
        self.lora_config = lora_config
        self.trainer_config = trainer_config

    # Load pretrained base model and tokenizer
    def _load_basic_model(self):
        print("[INFO] Loading base model and tokenizer...")
        if self.trainer_config.precision == "full":
            dtype = torch.float32
        elif self.trainer_config.precision == "half":
            dtype = torch.bfloat16
        else:
            raise ValueError("Precision setting not implemented")

        self.base_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.basic_config.base_model,
            device_map="auto",
            torch_dtype=dtype
        )

        print(self.base_model)

        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.basic_config.tokenizer
        )
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = self.trainer_config.tokenizer_padding_side


        self.vocab = {}
        PW_WORD = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ "
        for w in PW_WORD:
            self.vocab[w] = self.tokenizer(w)["input_ids"][-1]
        self.vocab[self.tokenizer.eos_token] = self.tokenizer.eos_token_id
    
    # Prepare dataset for training and validation
    def _prepare_data_for_training(self, seo: Literal["trawling", "targeted"]):
        print(f"[INFO] Preparing data for training: scenarios = {seo}")
        if seo == "targeted":
            self.train_ds = load_dataset("json", data_files=self.basic_config.train_data_path, split="train")

            self.encoded_train_ds = self.train_ds.map(
                process_train_targeted,
                fn_kwargs={
                    "tokenizer": self.tokenizer,
                    "prompt_id": self.trainer_config.prompt_template_id,
                    "vocab": self.vocab,
                },
            )

            if self.basic_config.validation_path:
                self.validation_ds = load_dataset("json", data_files=self.basic_config.validation_path, split="train")
                self.encoded_val_ds = self.validation_ds.map(
                    process_val_targeted,
                    fn_kwargs={
                        "tokenizer": self.tokenizer,
                        "prompt_id": self.trainer_config.prompt_template_id,
                        "vocab": self.vocab
                    },
                )
            else:
                train_and_val = self.encoded_train_ds.train_test_split(test_size=0.05, seed=42)
                self.encoded_train_ds = train_and_val["train"]
                self.encoded_val_ds = train_and_val["test"]

        elif seo == "trawling":
            data = pd.read_csv(self.basic_config.train_data_path, sep="\t", names=["password"],
                               quoting=3, dtype=str, keep_default_na=False)
            self.train_ds = Dataset.from_pandas(data, split=["train"])

            self.encoded_train_ds = self.train_ds.map(
                process_train_trawling,
                fn_kwargs={
                    "tokenizer": self.tokenizer,
                    "prompt_id": self.trainer_config.prompt_template_id,
                    "vocab": self.vocab
                }
            )
            train_and_val = self.encoded_train_ds.train_test_split(test_size=0.05, seed=42)
            self.encoded_train_ds = train_and_val["train"]
            self.encoded_val_ds = train_and_val["test"]
            print(f"[INFO] Number of training samples: {len(self.encoded_train_ds)}")
            print(f"[INFO] Number of validation samples: {len(self.encoded_val_ds)}")
    # Train the LoRA-adapted model
    def _train(self):
        print("[INFO] Initializing PEFT model and starting training...")
        self.peft_model = get_peft_model(self.base_model, self.lora_config)
        self.peft_model.print_trainable_parameters()

        self.trainer = Trainer(
            model=self.peft_model,
            args=self.train_args,
            data_collator=DataCollatorForSeq2Seq(
                tokenizer=self.tokenizer,
                padding=True,
                label_pad_token_id=-100
            ),
            train_dataset=self.encoded_train_ds,
            eval_dataset=self.encoded_val_ds,
            processing_class = self.tokenizer
        )

        training_begin_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        self.trainer.train()
        training_end_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        print(f"[INFO] Training finished. Duration: {training_begin_time} ~ {training_end_time}")
        self._final_save(training_begin_time, training_end_time)

    # Save final model and config to disk
    def _final_save(self, bt, et):
        print("[INFO] Saving final model and configuration...")
        config = {
            "training begin time": bt,
            "training end time": et,
            "basic config": self.basic_config.dict(),
            "trainer config": self.trainer_config.dict(),
            "lora config": dict(self.lora_config),
            "training config": self.train_args.to_dict(),
        }

        with open(f"{self.train_args.output_dir}/train_config.json", "w") as f:
            json.dump(config, f, indent=2)
        self.trainer.save_model(f"{self.train_args.output_dir}/final/")

    # Public method to start the entire training process
    def train(self, seo: Literal["trawling", "targeted"]):
        print("[INFO] Starting full training workflow...")
        self._load_basic_model()
        self._prepare_data_for_training(seo=seo)
        self._train()
