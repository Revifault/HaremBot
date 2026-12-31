import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import pickle
import os
from huggingface_hub import HfApi
# from paths import *
os.makedirs("/workspace/results/qlora-9b/final", exist_ok=True)

def trainQLORA(test_run=False):
    # with open(f"{CLOUD_DATA_DIR}/upload/prepared_dataset.pkl", "rb") as f:
    #     raw_dataset = pickle.load(f)
    assert torch.cuda.is_available(), "Needs a CUDA (or ROCm) GPU"

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3

    batch_size = 1 if vram_gb < 15 else 2 if vram_gb < 22 else 4
    accum_steps = 16 // batch_size  # effective batch stays 16


    with open("/workspace/data/prepared_dataset.pkl", "rb") as file:
        raw_dataset = pickle.load(file)
    train_dataset = Dataset.from_list(raw_dataset["train"])
    validate_dataset = Dataset.from_list(raw_dataset["validate"])

    model_name = os.environ["Base_Model"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit= True,
        bnb_4bit_compute_dtype= dtype,
        bnb_4bit_quant_type= "nf4",
        bnb_4bit_use_double_quant= True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config= bnb_config,
        device_map= {"": 0},
        dtype= dtype,
        attn_implementation= "sdpa",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name) # noqa
    try:
        tokenizer.apply_chat_template(train_dataset[0]["messages"], tokenize= False)
    except Exception as e:
        print (str(e), "chat template not supported")

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r= 16,
        lora_alpha= 32,
        target_modules= "all-linear",
        lora_dropout= 0.05,
        bias= "none",
        task_type= "CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir="/workspace/results/qlora-9b-results",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=accum_steps,
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=1 if test_run else 10,
        save_strategy="steps",
        save_steps=5 if test_run else 100,
        eval_strategy="steps",
        eval_steps=5 if test_run else 100,
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        max_steps=10 if test_run else 1000,
        max_length=800,
    )

    trainer = SFTTrainer(
        model= model,
        args= training_args,
        train_dataset= train_dataset,
        eval_dataset= validate_dataset,
        processing_class= tokenizer,
    )

    if not use_bf16:
        for p in trainer.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    trainer.train()
    trainer.save_model("/workspace/results/qlora-9b/final")

    print("Uploading model to Hugging Face...")
    try:
        author_id = os.environ["author_id"]
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_folder(
            folder_path="/workspace/results/qlora-9b/final",
            repo_id="minhphamtdn2310/HaremBot",
            path_in_repo=f"results/{author_id}_qlora-9b/final",
            repo_type="dataset"
        )
        print("Upload complete!")
    except Exception as e:
        print(f"Upload error: {e}")
        raise e

trainQLORA()