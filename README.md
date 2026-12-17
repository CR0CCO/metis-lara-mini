# METIS Lara Mini — Laboratorio di Fine-Tuning Turistico (IIS Bernalda-Ferrandina)

Progetto didattico e pipeline tecnica per valutare, testare e specializzare (fine-tuning **QLoRA 4-bit**) il modello europeo open-weights **`translated/Lara-4-Mini-Base`** (Translated) come **Concierge Culturale Multilingua** per la Basilicata Ionica (Bernalda, Metaponto, Matera e Costa Ionica).

Sviluppato nell'ambito dell'ecosistema **METIS — Smart Tourism AI-OS** per il laboratorio *"Cittadini Temporanei Digitali"* dell'**I.I.S. Bernalda - Ferrandina** (Indirizzo Turismo, PN Scuola e Competenze 2021-2027, CUP `F44D25001590007`).

---

## Struttura del Repository

```text
METIS_LARA_MINI/
├── docs/
│   └── SCHEDA_TECNICA_UDA_LARA_MINI_IIS_BERNALDA.md   # Scheda tecnica + UDA didattica 16h (4 moduli, rubrica 100 pt)
├── dataset/
│   ├── README_FORMATO_JSONL.md                        # Specifica formato JSONL turistico + regole anti-PII
│   ├── turismo_basilicata_sample.jsonl                # 12 esempi multilingua IT/EN/FR/DE/ES (train)
│   └── turismo_basilicata_eval.jsonl                  # 4 esempi di validazione (eval)
├── scripts/
│   ├── README.md                                      # Guida passo-passo di laboratorio
│   ├── requirements.txt                               # Dipendenze Python (transformers>=5.24.0, peft, trl, bitsandbytes)
│   ├── validate_dataset.py                            # Validatore schema JSONL, duplicati e anti-PII
│   ├── test_lara_mini.py                              # Check ambiente CUDA/HF + test Transformers (base/LoRA) e SGLang
│   ├── train_qlora_16gb.py                            # Template fine-tuning QLoRA 4-bit per GPU NVIDIA 16 GB
│   └── serve_sglang_docker.ps1                        # Launcher Docker GPU SGLang (API OpenAI-compatible)
└── PROJECT_MEMORY.md                                  # Memoria tecnica e vincoli del sottoprogetto
```

---

## Avvio Rapido (su Lenovo Server RTX PRO 2000 16 GB o altro PC CUDA)

### 1. Clona il repository
```bash
git clone https://github.com/CR0CCO/metis-lara-mini.git
cd metis-lara-mini
```

### 2. Crea l'ambiente virtuale e installa le dipendenze
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r scripts/requirements.txt
```

**Linux / WSL2 (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r scripts/requirements.txt
# Opzionale consigliato su Linux CUDA:
# pip install flash-linear-attention causal-conv1d
```

### 3. Autenticazione Hugging Face (repository gated)
Richiedi accesso su [`translated/Lara-4-Mini-Base`](https://huggingface.co/translated/Lara-4-Mini-Base), poi imposta il token:
```powershell
$env:HF_TOKEN = "hf_..."
```
*(Linux: `export HF_TOKEN="hf_..."`)*

### 4. Verifica ambiente, dataset e dry-run
```bash
python scripts/test_lara_mini.py --check-env
python scripts/validate_dataset.py dataset/turismo_basilicata_sample.jsonl
python scripts/train_qlora_16gb.py --dry-run
```

### 5. Avvia il fine-tuning QLoRA (GPU NVIDIA 16 GB)
```bash
python scripts/train_qlora_16gb.py \
  --train-file dataset/turismo_basilicata_sample.jsonl \
  --eval-file dataset/turismo_basilicata_eval.jsonl \
  --output-dir outputs/lara_mini_turismo_lora \
  --epochs 3 \
  --max-seq-length 1024
```

### 6. Testa l'adapter LoRA addestrato
```bash
python scripts/test_lara_mini.py \
  --mode transformers \
  --load-in-4bit \
  --adapter-path outputs/lara_mini_turismo_lora \
  --chat \
  --prompt "Cosa sono le Tavole Palatine di Metaponto e perché sono importanti?"
```

---

## Avvertenze di Licenza e Privacy
* **Modello `translated/Lara-4-Mini-Base`:** i pesi sono distribuiti da Translated con licenza **`CC BY-NC-SA 4.0`** (uso didattico/ricerca non commerciale); codice e tokenizer sono `Apache 2.0`. Non ridistribuire pesi o adapter a fini commerciali senza autorizzazione scritta di Translated.
* **Script e materiali didattici in questo repository:** uso didattico/open per il laboratorio scolastico; evitare di caricare dati personali (PII) nei dataset (verificare sempre con `scripts/validate_dataset.py`).
