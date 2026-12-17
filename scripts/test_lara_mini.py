#!/usr/bin/env python3
"""Script di diagnostica ambiente e test inferenza per translated/Lara-4-Mini-Base.

Supporta tre modalità:
1. --check-env        : verifica Python, PyTorch, CUDA/VRAM, versioni librerie e presenza HF_TOKEN.
2. --mode transformers: esegue inferenza locale con Hugging Face Transformers (base o con --adapter-path LoRA).
3. --mode sglang      : interroga un server locale SGLang OpenAI-compatible (es. http://localhost:30000/v1).

Esempi:
    python scripts/test_lara_mini.py --check-env
    python scripts/test_lara_mini.py --mode transformers --prompt "Le Tavole Palatine di Metaponto sono"
    python scripts/test_lara_mini.py --mode transformers --adapter-path outputs/lara_mini_turismo_lora --chat --prompt "Cosa visitare a Bernalda?"
    python scripts/test_lara_mini.py --mode sglang --base-url http://localhost:30000/v1 --prompt "Benvenuti a Matera,"
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import sys
from pathlib import Path

DEFAULT_MODEL_ID = "translated/Lara-4-Mini-Base"
DEFAULT_SYSTEM_PROMPT = (
    "Sei il concierge culturale multilingua del laboratorio METIS per la Basilicata Ionica "
    "(Bernalda, Metaponto e Matera). Rispondi con tono accogliente, accurato e rispettoso della cultura locale."
)


def format_chat_prompt(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Formatta un prompt conversazionale coerente con lo script train_qlora_16gb.py."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def check_environment() -> int:
    print("=== Diagnostica Ambiente METIS_LARA_MINI ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    hf_token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(f"HF_TOKEN impostato: {'SI' if hf_token_present else 'NO (necessario per repo gated Lara-4-Mini-Base)'}")

    packages = [
        ("torch", None),
        ("transformers", "5.24.0"),
        ("accelerate", None),
        ("peft", None),
        ("trl", None),
        ("bitsandbytes", None),
        ("datasets", None),
        ("flash-linear-attention", None),
        ("causal-conv1d", None),
    ]
    print("\nLibrerie Python:")
    for pkg_name, min_ver in packages:
        try:
            ver = importlib.metadata.version(pkg_name)
            note = f" (min consigliata >= {min_ver})" if min_ver else ""
            print(f"  [OK]   {pkg_name}: {ver}{note}")
        except importlib.metadata.PackageNotFoundError:
            opt = " (opzionale ma consigliato su CUDA)" if pkg_name in {"flash-linear-attention", "causal-conv1d"} else ""
            print(f"  [MISS] {pkg_name}: non installato{opt}")

    print("\nHardware GPU / CUDA:")
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            for i in range(count):
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024**3)
                bf16_ok = torch.cuda.is_bf16_supported()
                print(f"  [GPU {i}] {props.name} — VRAM: {vram_gb:.2f} GB — BF16: {'SI' if bf16_ok else 'NO'}")
                if vram_gb < 15.0:
                    print("  [WARN] VRAM < 16 GB: ridurre --max-seq-length (es. 512) per QLoRA.")
        else:
            print("  [WARN] Nessuna GPU CUDA rilevata. Usare workstation NVIDIA 16 GB per training/inferenza.")
    except ImportError:
        print("  [MISS] PyTorch non installato.")

    return 0


def run_transformers_test(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    token = os.environ.get("HF_TOKEN") or None
    print(f"[INFO] Caricamento tokenizer da {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, token=token)

    model_kwargs: dict = {
        "trust_remote_code": True,
        "device_map": "auto",
        "token": token,
    }
    if args.use_kernels:
        model_kwargs["use_kernels"] = True

    if args.load_in_4bit:
        print("[INFO] Caricamento modello in 4-bit NF4 (modalità low-VRAM 16 GB)...")
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)

    if args.adapter_path:
        from peft import PeftModel

        adapter_dir = Path(args.adapter_path)
        if not adapter_dir.exists():
            print(f"[ERRORE] Cartella adapter LoRA non trovata: {adapter_dir}", file=sys.stderr)
            return 2
        print(f"[INFO] Applicazione adapter LoRA da {adapter_dir}...")
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    model.eval()

    final_prompt = format_chat_prompt(args.prompt, args.system_prompt) if args.chat else args.prompt
    inputs = tokenizer(final_prompt, return_tensors="pt").to(model.device)

    print("\n--- Prompt ---")
    print(final_prompt)
    print("\n--- Generazione ---")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            top_p=0.9 if args.temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
    if args.chat and "<|im_end|>" in generated:
        generated = generated.split("<|im_end|>", 1)[0]
    print(generated.strip())
    return 0


def run_sglang_test(args: argparse.Namespace) -> int:
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    final_prompt = format_chat_prompt(args.prompt, args.system_prompt) if args.chat else args.prompt

    print(f"[INFO] Richiesta completion a SGLang ({args.base_url}) — modello: {args.model_id}")
    resp = client.completions.create(
        model=args.model_id,
        prompt=final_prompt,
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        stop=["<|im_end|>"] if args.chat else None,
    )
    text = resp.choices[0].text or ""
    print("\n--- Risposta SGLang ---")
    print(text.strip())
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostica e test inferenza per translated/Lara-4-Mini-Base.")
    parser.add_argument("--check-env", action="store_true", help="Verifica ambiente Python/CUDA/HF senza caricare pesi.")
    parser.add_argument(
        "--mode",
        choices=["transformers", "sglang"],
        default="transformers",
        help="Backend di inferenza da testare (default: transformers).",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help=f"ID modello HF (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument("--adapter-path", default=None, help="Percorso ad un adapter LoRA fine-tunato (solo transformers).")
    parser.add_argument("--load-in-4bit", action="store_true", help="Carica il modello in 4-bit NF4 (consigliato su 16 GB).")
    parser.add_argument("--use-kernels", action="store_true", help="Abilita kernel ottimizzati da Hugging Face Hub.")
    parser.add_argument("--chat", action="store_true", help="Usa il template chat usato in QLoRA (utile con adapter LoRA).")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="System prompt per modalità --chat.")
    parser.add_argument(
        "--prompt",
        default="Le Tavole Palatine di Metaponto sono",
        help="Testo/domanda di test.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Numero massimo di token generati.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Temperatura di campionamento (0 = greedy).")
    parser.add_argument("--base-url", default="http://localhost:30000/v1", help="Endpoint OpenAI-compatible SGLang.")
    parser.add_argument("--api-key", default="EMPTY", help="API key per SGLang locale.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check_env:
        return check_environment()
    if args.mode == "transformers":
        return run_transformers_test(args)
    return run_sglang_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
