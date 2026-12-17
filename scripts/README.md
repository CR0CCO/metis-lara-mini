# Pipeline Tecnica — `METIS_LARA_MINI` (`scripts/`)

Questa cartella contiene gli script operativi per validare i dataset turistici, verificare l'ambiente CUDA/Hugging Face, testare `translated/Lara-4-Mini-Base` (in locale o via SGLang) ed eseguire il fine-tuning **QLoRA 4-bit** su workstation con **GPU NVIDIA 16 GB** (es. Lenovo P3 Ultra G2 con NVIDIA RTX PRO 2000 16 GB).

> **Avvertenza Licenza:** `translated/Lara-4-Mini-Base` è un repository **gated** con pesi sotto licenza **`CC BY-NC-SA 4.0`** (uso didattico/ricerca non commerciale). Prima del download, richiedere accesso su `https://huggingface.co/translated/Lara-4-Mini-Base` e autenticarsi con `hf auth login` (o impostare `HF_TOKEN`).

---

## 1. Setup Rapido Ambiente (Python 3.10+ / CUDA)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r scripts/requirements.txt
```

Login Hugging Face (una sola volta):
```powershell
$env:HF_TOKEN = "hf_..."
```

---

## 2. Ordine di Esecuzione in Laboratorio

### Step 1 — Validazione del dataset JSONL (anche senza GPU)
Controlla sintassi JSONL, struttura `messages`, bilanciamento lingue/categorie e assenza di dati personali (PII):
```powershell
python scripts/validate_dataset.py dataset/turismo_basilicata_sample.jsonl
python scripts/validate_dataset.py dataset/turismo_basilicata_eval.jsonl
```

### Step 2 — Verifica ambiente hardware, CUDA, librerie e token HF
```powershell
python scripts/test_lara_mini.py --check-env
```

### Step 3 — Test del modello Base (prima del fine-tuning)
```powershell
python scripts/test_lara_mini.py --mode transformers --prompt "Le Tavole Palatine di Metaponto sono"
```

### Step 4 — Simulazione training QLoRA (`--dry-run`, senza GPU)
Verifica formato prompt, dataset e configurazione LoRA prima di avviare l'addestramento:
```powershell
python scripts/train_qlora_16gb.py --dry-run
```

### Step 5 — Fine-Tuning QLoRA su GPU NVIDIA 16 GB
```powershell
python scripts/train_qlora_16gb.py `
  --train-file dataset/turismo_basilicata_sample.jsonl `
  --eval-file dataset/turismo_basilicata_eval.jsonl `
  --output-dir outputs/lara_mini_turismo_lora `
  --epochs 3 `
  --max-seq-length 1024
```
*(Opzionale, solo con PEFT recente e VRAM verificata: aggiungere `--include-moe-experts` per includere i parametri 3D degli esperti MoE tramite `target_parameters`.)*

### Step 6 — Test dell'adapter LoRA addestrato (confronto A/B)
```powershell
python scripts/test_lara_mini.py `
  --mode transformers `
  --adapter-path outputs/lara_mini_turismo_lora `
  --chat `
  --prompt "Cosa sono le Tavole Palatine di Metaponto e perché sono importanti?"
```

### Step 7 — Serving OpenAI-Compatible in Laboratorio (SGLang Docker)
```powershell
.\scripts\serve_sglang_docker.ps1
python scripts/test_lara_mini.py --mode sglang --base-url http://localhost:30000/v1 --prompt "Bernalda è un borgo della Basilicata"
```
