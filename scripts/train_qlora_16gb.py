#!/usr/bin/env python3
"""Template di fine-tuning QLoRA (4-bit NF4) per translated/Lara-4-Mini-Base su GPU NVIDIA 16 GB.

Progettato per il laboratorio didattico METIS dell'I.I.S. Bernalda - Ferrandina
(Lenovo ThinkStation P3 Ultra G2 — NVIDIA RTX PRO 2000 16 GB CUDA).

Caratteristiche chiave:
- Quantizzazione 4-bit NF4 con double quantization e compute dtype bf16.
- Target LoRA specifici per l'architettura ibrida di Lara-4-Mini-Base:
  * Standard Attention: q_proj, k_proj, v_proj, o_proj
  * Gated DeltaNet (GDN): in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj
  * Opzionale (--include-moe-experts): target_parameters per esperti MoE 3D
    (mlp.experts.gate_up_proj, mlp.experts.down_proj).
- Formattazione ChatML-like esplicita (necessaria perché Lara-4-Mini-Base è un modello Base).
- Modalità --dry-run per verificare dataset, formattazione e iperparametri senza GPU.

Uso rapido:
    python scripts/train_qlora_16gb.py --dry-run
    python scripts/train_qlora_16gb.py --train-file dataset/turismo_basilicata_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "translated/Lara-4-Mini-Base"
DEFAULT_TRAIN_FILE = Path("dataset/turismo_basilicata_sample.jsonl")
DEFAULT_EVAL_FILE = Path("dataset/turismo_basilicata_eval.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/lara_mini_turismo_lora")

# Moduli lineari ufficiali di Lara-4-Mini-Base (Standard Attention + Gated DeltaNet)
LARA_TARGET_MODULES = [
    # Standard Attention (sliding-window & global)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Gated DeltaNet (14 layer linear attention)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]

# Parametri 3D degli esperti MoE instradati (opzionale: richiede PEFT recente con target_parameters)
LARA_MOE_TARGET_PARAMETERS = [
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
]


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"File dataset non trovato: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if "messages" not in obj or not isinstance(obj["messages"], list):
                raise ValueError(f"{path} riga {line_no}: campo 'messages' mancante o non valido.")
            records.append(obj)
    return records


def format_messages_for_base_model(messages: list[dict[str, str]], eos_token: str = "") -> str:
    """Converte la lista 'messages' in testo strutturato per SFT su modello Base."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"].strip()
        content = msg["content"].strip()
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    text = "\n".join(parts)
    if eos_token and not text.endswith(eos_token):
        text += eos_token
    return text


def run_dry_run(args: argparse.Namespace) -> int:
    print("=== DRY-RUN QLoRA 16 GB — METIS Lara Mini ===")
    train_records = load_jsonl_records(args.train_file)
    eval_records = load_jsonl_records(args.eval_file) if args.eval_file and args.eval_file.exists() else []

    print(f"Modello target       : {args.model_id}")
    print(f"Dataset train        : {args.train_file} ({len(train_records)} esempi)")
    print(f"Dataset eval         : {args.eval_file} ({len(eval_records)} esempi)")
    print(f"Output adapter dir   : {args.output_dir}")
    print(f"Profilo 16 GB VRAM   : 4-bit NF4 | seq_len={args.max_seq_length} | batch={args.batch_size} x grad_acc={args.grad_accum}")
    print(f"LoRA config          : r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"target_modules       : {LARA_TARGET_MODULES}")
    print(f"MoE target_parameters: {LARA_MOE_TARGET_PARAMETERS if args.include_moe_experts else 'DISATTIVATO (consigliato su 16 GB)'}")

    if train_records:
        sample_text = format_messages_for_base_model(train_records[0]["messages"], eos_token="<|eos|>")
        print("\n--- Anteprima Primo Esempio Formattato ---")
        print(sample_text[:700] + ("..." if len(sample_text) > 700 else ""))

    print("\n[OK] Dry-run completato senza errori. Pronto per l'esecuzione su GPU NVIDIA 16 GB.")
    return 0


def run_training(args: argparse.Namespace) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        print(
            "[ERRORE] Nessuna GPU CUDA rilevata. Questo script richiede una GPU NVIDIA (target: 16 GB VRAM). "
            "Usa --dry-run per testare la configurazione su CPU.",
            file=sys.stderr,
        )
        return 2

    token = os.environ.get("HF_TOKEN") or None
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"[INFO] GPU attiva: {torch.cuda.get_device_name(0)} | compute_dtype={compute_dtype}")
    print(f"[INFO] Caricamento tokenizer da {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    eos_token = tokenizer.eos_token or ""
    train_raw = load_jsonl_records(args.train_file)
    train_ds = Dataset.from_list(
        [{"text": format_messages_for_base_model(r["messages"], eos_token=eos_token)} for r in train_raw]
    )

    eval_ds = None
    if args.eval_file and args.eval_file.exists():
        eval_raw = load_jsonl_records(args.eval_file)
        eval_ds = Dataset.from_list(
            [{"text": format_messages_for_base_model(r["messages"], eos_token=eos_token)} for r in eval_raw]
        )

    print("[INFO] Caricamento modello in 4-bit NF4 (QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        token=token,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_kwargs: dict[str, Any] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": LARA_TARGET_MODULES,
    }
    if args.include_moe_experts:
        lora_kwargs["target_parameters"] = LARA_MOE_TARGET_PARAMETERS

    peft_config = LoraConfig(**lora_kwargs)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_ds is not None else "no",
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("[INFO] Avvio fine-tuning QLoRA...")
    trainer.train()

    print(f"[INFO] Salvataggio adapter LoRA e tokenizer in {args.output_dir}...")
    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print("[OK] Fine-tuning completato con successo!")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA 16 GB per translated/Lara-4-Mini-Base.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help=f"Repository HF (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE, help="Percorso dataset JSONL di training.")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE, help="Percorso dataset JSONL di validazione.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Cartella di salvataggio adapter LoRA.")
    parser.add_argument("--epochs", type=int, default=3, help="Numero epoche di addestramento (default: 3).")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Lunghezza massima sequenza (default: 1024 per 16 GB).")
    parser.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per GPU (default: 1).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Passi di gradient accumulation (default: 8 -> batch effettivo 8).")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate (default: 2e-4).")
    parser.add_argument("--lora-r", type=int, default=16, help="Rango LoRA r (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="Fattore di scala lora_alpha (default: 32).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="Dropout LoRA (default: 0.05).")
    parser.add_argument(
        "--include-moe-experts",
        action="store_true",
        help="Include i tensori 3D degli esperti MoE tramite target_parameters (più VRAM, richiede PEFT recente).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed riproducibilità (default: 42).")
    parser.add_argument("--dry-run", action="store_true", help="Valida dataset e configurazione senza avviare il training GPU.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run(args)
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
