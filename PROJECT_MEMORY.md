# PROJECT_MEMORY — METIS_LARA_MINI

- **Cartella di progetto:** `D:\CARTELLA_ANTIGRAVITY\METIS_LARA_MINI\`
- **Data inizializzazione:** 17/12/2026
- **Progetto collegato:** `METIS — Smart Tourism AI-OS` (`D:\CARTELLA_ANTIGRAVITY\HERMES_AREAWI\`) — Laboratorio *"Cittadini Temporanei Digitali"* (I.I.S. Bernalda - Ferrandina, Indirizzo Turismo).

---

## 1. Obiettivo del Sottoprogetto
Valutare, preparare e sperimentare l'impiego del modello italiano open-weights **`translated/Lara-4-Mini-Base`** (sviluppato da **Translated**) come **modello di supporto / laboratorio didattico di fine-tuning** per il turismo territoriale (Basilicata / Matera / Metaponto / Bernalda) nell'ecosistema scolastico **METIS**.

---

## 2. Scheda Tecnica Modello Target (`translated/Lara-4-Mini-Base`)
- **Repository Hugging Face (gated):** `https://huggingface.co/translated/Lara-4-Mini-Base`
- **Architettura:** MoE ibrido (Gated DeltaNet + sliding-window attention + global attention), **7,2B parametri totali**, **0,6B attivi per token**.
- **Contesto:** fino a **128k token**.
- **Lingue:** 45 lingue (incluse tutte le 24 lingue ufficiali UE), pre-addestrato da zero su 6T token.
- **Natura:** modello **Base** (non Instruct/Chat, non tool-calling nativo) → richiede **SFT / LoRA fine-tuning** per compiti conversazionali o di traduzione/concierge.
- **Stack inferenza/training:** PyTorch + Hugging Face `transformers` (`>= 5.24.0`), `flash-linear-attention`, `causal-conv1d`, serving OpenAI-compatible via **SGLang** (Docker GPU). Non ancora compatibile nativamente con GGUF / `llama.cpp` / Ollama / MLX su Apple Silicon.

---

## 3. Vincoli Legali e Architetturali (OBBLIGATORI)
1. **Licenza `CC BY-NC-SA 4.0` (pesi) / `Apache 2.0` (codice e tokenizer):**
   - **NON includere** nei pacchetti commerciali venduti da `areawi` su MePA (`AW-SOFTSUITE-AI-2026`) senza autorizzazione commerciale scritta di Translated.
   - **Ammesso** come attività didattica/di ricerca diretta della scuola (ente non-profit) o tramite accordo/partnership dedicata con Translated. Eventuali pesi derivati redistribuiti ereditano `CC BY-NC-SA 4.0`.
2. **Hardware Target:**
   - **Lenovo P3 Ultra G2 (NVIDIA RTX PRO 2000 16 GB CUDA):** target primario per inferenza Docker/SGLang e laboratori di QLoRA/LoRA fine-tuning.
   - **Mac Studio 128 GB (Metal):** non target finché non arriva supporto upstream `llama.cpp` / `mlx-lm` per Gated DeltaNet.
3. **Ruolo in METIS:**
   - Modello ausiliario (`auxiliary_client.py`) / **Concierge multilingua** (traduzione culturale, riscrittura, FAQ turistiche UE) e **UDA didattica sul fine-tuning**.
   - **Non** sostituisce il modello agentico principale Apache 2.0 per tool-calling complesso (`areawi_rag`, `areawi_pms`, `areawi_nextcloud`, `areawi_aios`).

---

## 4. Struttura Cartella e Deliverable Pronti
- `PROJECT_MEMORY.md` — memoria operativa e vincoli del sottoprogetto.
- `docs/`
  - `SCHEDA_TECNICA_UDA_LARA_MINI_IIS_BERNALDA.md` — scheda tecnica hardware/software (RTX PRO 2000 16 GB, architettura Gated DeltaNet + MoE, vincoli `CC BY-NC-SA 4.0`) + UDA didattica 16 ore (4 moduli, rubrica 100 pt) per l'I.I.S. Bernalda - Ferrandina.
- `dataset/`
  - `README_FORMATO_JSONL.md` — specifica ufficiale del formato JSONL turistico multilingua + regole anti-PII/GDPR.
  - `turismo_basilicata_sample.jsonl` — dataset di addestramento dimostrativo (12 esempi IT/EN/FR/DE/ES su Bernalda, Metaponto, Matera, Costa Ionica).
  - `turismo_basilicata_eval.jsonl` — dataset di validazione dimostrativo (4 esempi).
- `scripts/`
  - `README.md` — guida operativa passo-passo per il laboratorio.
  - `requirements.txt` — dipendenze Python (`transformers>=5.24.0`, `peft`, `trl`, `bitsandbytes`, ecc.).
  - `validate_dataset.py` — validatore schema JSONL, duplicati, statistiche UDA e controllo anti-PII.
  - `test_lara_mini.py` — diagnostica ambiente (`--check-env`) e test inferenza Transformers (base / adapter LoRA) o SGLang OpenAI-compatible.
  - `train_qlora_16gb.py` — template fine-tuning QLoRA 4-bit NF4 per GPU NVIDIA 16 GB con `target_modules` ufficiali di Lara-4-Mini-Base (Attention + Gated DeltaNet + flag opzionale `--include-moe-experts`) e modalità `--dry-run`.
  - `serve_sglang_docker.ps1` — launcher Docker GPU SGLang per serving OpenAI-compatible in laboratorio.
