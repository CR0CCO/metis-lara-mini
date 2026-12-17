# Scheda Tecnica & Unità di Apprendimento (UDA)
## Laboratorio di Fine-Tuning `Lara-4-Mini-Base` per il Turismo Territoriale

> **Istituto:** I.I.S. Bernalda - Ferrandina (MT) — Indirizzo Turismo  
> **Laboratorio:** *"Cittadini Temporanei Digitali"* (PN Scuola e Competenze 2021-2027, FESR RSO4.2.A3.B — CUP `F44D25001590007`)  
> **Ecosistema di riferimento:** `METIS — Smart Tourism AI-OS` (modulo ausiliario / laboratorio didattico)  
> **Modello target:** `translated/Lara-4-Mini-Base` (Translated, open-weights europeo)  
> **Versione documento:** 1.0 — 17/12/2026

---

## Parte I — Scheda Tecnica di Laboratorio

### 1. Inquadramento e Ruolo nell'Ecosistema METIS
Il sottoprogetto **METIS Lara Mini** affianca al modello agentico principale (Apache 2.0, dedicato a RAG, tool-calling e gestione PMS/Nextcloud) un **laboratorio didattico di specializzazione (fine-tuning)** basato sul modello linguistico italiano/europeo **`translated/Lara-4-Mini-Base`**.

In quanto modello **Base** (pre-addestrato ma privo di allineamento conversazionale), `Lara-4-Mini-Base` rappresenta lo strumento ideale per far comprendere agli studenti dell'indirizzo Turismo come nasce un assistente AI verticale: dal modello generico grezzo fino al **Concierge Culturale Multilingua** capace di accogliere i visitatori di Bernalda, Metaponto, Matera e della Costa Ionica nelle lingue dell'Unione Europea.

### 2. Specifiche Tecniche del Modello

| Parametro | Specifica |
| :--- | :--- |
| **Identificativo Hugging Face** | `translated/Lara-4-Mini-Base` *(repository gated: richiede accesso approvato e `HF_TOKEN`)* |
| **Sviluppatore** | Translated (Italia / UE) |
| **Architettura** | Mixture-of-Experts (MoE) ibrido: **34 layer totali** (14 layer **Gated DeltaNet** a linear attention + layer *sliding-window attention* + *global attention*) |
| **Dimensione Parametri** | **7,2 miliardi** totali — **0,6 miliardi** attivi per singolo token |
| **Finestra di Contesto** | Fino a **128.000 token** |
| **Copertura Linguistica** | **45 lingue**, incluse tutte le **24 lingue ufficiali dell'Unione Europea** (pre-addestrato da zero su 6T token) |
| **Natura del Checkpoint** | **Base model** (completamento testo, non chat/instruct nativo, non tool-calling nativo) |
| **Stack Software Richiesto** | Python 3.10+, PyTorch (CUDA), `transformers >= 5.24.0`, `accelerate`, `peft`, `trl`, `bitsandbytes`, `flash-linear-attention`, `causal-conv1d` |
| **Serving OpenAI-Compatible** | **SGLang** (container Docker GPU o installazione nativa Linux/WSL2) |
| **Compatibilità Attuale** | CUDA GPU (NVIDIA). *Non ancora supportato nativamente in formato GGUF / `llama.cpp` / Ollama / Apple Silicon MLX* |

### 3. Profilo Hardware Target di Laboratorio

| Risorsa | Configurazione Target | Utilizzo nel Laboratorio |
| :--- | :--- | :--- |
| **Workstation AI Primaria** | **Lenovo ThinkStation P3 Ultra G2** con GPU **NVIDIA RTX PRO 2000 (16 GB GDDR6 ECC, CUDA)** | Inferenza locale Docker/SGLang + Training **QLoRA 4-bit** (`bf16` compute, gradient checkpointing) |
| **Nodo Server AI (Mac Studio 128 GB)** | Apple Silicon Unified Memory | **Non target** per `Lara-4-Mini-Base` fino a supporto upstream `llama.cpp` / `mlx-lm` per Gated DeltaNet |
| **Storage Dati & Adapter** | SSD NVMe locale + cartella condivisa di laboratorio | Cache pesi Hugging Face (~15 GB), dataset JSONL, checkpoint adapter LoRA (~50–150 MB ciascuno) |

### 4. Budget VRAM Stimato per QLoRA su 16 GB

| Componente in VRAM | Stima (QLoRA 4-bit NF4, `seq_len=1024`, `batch=1`) |
| :--- | :--- |
| Pesi modello quantizzati 4-bit NF4 (7,2B totali) | ~4,8 – 5,5 GB |
| Adapter LoRA (`r=16`, Attention + GDN) + stati ottimizzatore `paged_adamw_8bit` | ~0,8 – 1,5 GB |
| Attivazioni (con `gradient_checkpointing=True`) + KV/workspace CUDA | ~2,5 – 4,0 GB |
| **Totale stimato** | **~8,5 – 11,0 GB** *(margine di sicurezza ~5 GB su RTX PRO 2000 16 GB)* |

> **Nota tecnica sull'architettura Gated DeltaNet + MoE:** in fase di caricamento `transformers`, le proiezioni di ingresso dei layer Gated DeltaNet vengono esposte come `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` e `out_proj`, affiancate alle proiezioni classiche `q_proj`, `k_proj`, `v_proj`, `o_proj`. Gli esperti MoE instradati usano tensori 3D (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`), indirizzabili opzionalmente via `target_parameters` di PEFT. Su 16 GB di VRAM il profilo didattico predefinito adatta **Attention + Gated DeltaNet** (stabile, veloce, basso impatto VRAM).

### 5. Governance Legale, Licenza e Privacy (Vincoli Obbligatori)

1. **Licenza Duale del Modello:**
   - **Pesi del modello:** `CC BY-NC-SA 4.0` (*Attribuzione — Non commerciale — Condividi allo stesso modo*).
   - **Codice e Tokenizer:** `Apache 2.0`.
2. **Separazione Commerciale vs. Didattica (Conformità MePA):**
   - I pesi di `translated/Lara-4-Mini-Base` **non devono essere inclusi** in pacchetti software commerciali venduti da operatori economici (es. `areawi` / `AW-SOFTSUITE-AI-2026`) senza preventiva licenza commerciale scritta da parte di Translated.
   - L'utilizzo è **pienamente lecito** come attività didattica e di ricerca svolta direttamente dall'**I.I.S. Bernalda - Ferrandina** (istituzione scolastica pubblica non-profit). Gli studenti scaricano/accedono al repository con account istituzionale/didattico previa accettazione della licenza su Hugging Face.
   - Eventuali adapter o pesi derivati condivisi all'esterno ereditano la clausola **ShareAlike (`CC BY-NC-SA 4.0`)**.
3. **Sovranità del Dato, GDPR e AI Act:**
   - Addestramento e inferenza avvengono **100% in locale (offline)** sulla workstation di laboratorio, senza inviare dati di studenti o strutture ricettive a server cloud esterni.
   - I dataset turistici creati in classe **non devono contenere dati personali (PII)** di persone fisiche (nomi privati, email personali, numeri di cellulare, targhe). Lo script `scripts/validate_dataset.py` esegue un controllo automatico anti-PII prima del training.

---

## Parte II — Unità di Apprendimento (UDA) Didattica

### 1. Identificazione dell'UDA

| Campo | Dettaglio |
| :--- | :--- |
| **Titolo UDA** | **Dal Modello Base al Concierge Culturale Multilingua: Fine-Tuning Etico di Lara Mini per il Turismo della Magna Grecia** |
| **Destinatari** | Classi **IV e V** — Istituto Tecnico Economico, **Indirizzo Turismo** (I.I.S. Bernalda - Ferrandina) |
| **Durata Complessiva** | **16 ore** (4 Moduli da 4 ore ciascuno, in laboratorio) |
| **Discipline Coinvolte** | Discipline Turistiche e Aziendali (DTA), Geografia Turistica, Lingue Straniere (Inglese + Francese/Tedesco/Spagnolo), Arte e Territorio, Informatica/Competenze Digitali |
| **Prodotto Finale (Compito di Realtà)** | Un **dataset turistico multilingua validato** (`>= 60` esempi curati dalla classe su Bernalda, Metaponto, Matera e Costa Ionica) + un **adapter LoRA addestrato in locale** su `Lara-4-Mini-Base` + **relazione comparativa** prima/dopo il fine-tuning |

### 2. Competenze Target
- **Competenze chiave europee:** Competenza digitale (DigComp 2.2), Competenza multilinguistica, Competenza in materia di consapevolezza ed espressione culturali, Competenza imprenditoriale.
- **Competenze di indirizzo Turismo:**
  - Progettare, documentare e presentare servizi e prodotti turistici valorizzando il patrimonio culturale, archeologico ed enogastronomico locale.
  - Utilizzare strumenti digitali e sistemi di Intelligenza Artificiale locale per l'accoglienza, la traduzione culturale e la comunicazione turistica multilingua.
  - Valutare criticamente l'affidabilità, l'etica, la proprietà intellettuale e la conformità normativa (GDPR, licenze Creative Commons, AI Act) delle soluzioni AI nel settore hospitality.

### 3. Articolazione Didattica (4 Moduli — 16 Ore)

#### Modulo 1 (4 ore) — *Anatomia di un LLM Europeo: Modello Base vs. Assistente e Licenze Open*
- **Obiettivi:** Capire la differenza tra modello *Base* e modello *Instruct/Chat*; comprendere il concetto di *Mixture-of-Experts* (7,2B totali / 0,6B attivi) e di sovranità digitale europea; leggere una licenza `CC BY-NC-SA 4.0`.
- **Attività pratica in laboratorio:**
  - Verifica ambiente hardware/GPU con `python scripts/test_lara_mini.py --check-env`.
  - Test di completamento sul modello `Lara-4-Mini-Base` grezzo (`--mode transformers`): osservare come il modello base *continua* il testo invece di rispondere come un concierge.
  - Analisi guidata degli errori di dominio (informazioni generiche o imprecise su Metaponto, Tavole Palatine, Castello di Bernalda).

#### Modulo 2 (4 ore) — *Curatela del Dataset Turistico Multilingua (Data-Centric AI)*
- **Obiettivi:** Progettare esempi conversazionali ad alta qualità culturale e linguistica; applicare lo schema JSONL (`system`, `user`, `assistant`, `metadata`); prevenire allucinazioni e violazioni GDPR.
- **Attività pratica in laboratorio:**
  - Divisione della classe in 4 redazioni tematiche:
    1. *Archeologia & Magna Grecia* (Tavole Palatine, Museo Archeologico Nazionale di Metaponto, Pitagora).
    2. *Borghi & Identità* (Castello di Bernalda, Corso Umberto, Matera e i Sassi).
    3. *Enogastronomia & Esperienze* (prodotti DOP/IGP lucani, stagionalità, accoglienza rurale).
    4. *Mobilità, Accessibilità & Accoglienza Multilingua* (EN, FR, DE, ES, itinerari accessibili e sostenibili).
  - Redazione di 15–20 esempi per gruppo nel formato `dataset/turismo_basilicata_sample.jsonl`.
  - Controllo qualità automatico con `python scripts/validate_dataset.py dataset/<file_classe>.jsonl`.

#### Modulo 3 (4 ore) — *Laboratorio di Fine-Tuning QLoRA su GPU Locale (16 GB)*
- **Obiettivi:** Comprendere intuitivamente quantizzazione 4-bit (QLoRA) e adattatori a basso rango (LoRA); configurare e lanciare un addestramento supervisionato (SFT) monitorando *training loss* e uso della VRAM.
- **Attività pratica in laboratorio:**
  - Simulazione e controllo della configurazione senza GPU (`python scripts/train_qlora_16gb.py --dry-run`).
  - Avvio del fine-tuning su RTX PRO 2000 16 GB sul dataset consolidato della classe (`epochs=3`, `r=16`, `max_seq_length=1024`).
  - Osservazione in tempo reale dell'andamento della *loss* e dell'occupazione VRAM (`nvidia-smi`), salvataggio dell'adapter LoRA in `outputs/lara_mini_turismo_lora/`.

#### Modulo 4 (4 ore) — *Valutazione Comparativa, Etica e Deployment Locale*
- **Obiettivi:** Misurare oggettivamente il miglioramento prima e dopo il fine-tuning; individuare eventuali allucinazioni residue; pubblicare il servizio in rete locale di laboratorio.
- **Attività pratica in laboratorio:**
  - Confronto *A/B* sullo stesso set di 10 domande turistiche (IT/EN/FR/DE/ES) tra modello Base e modello con adapter LoRA (`python scripts/test_lara_mini.py --mode transformers --adapter-path outputs/lara_mini_turismo_lora`).
  - Compilazione della scheda di valutazione qualitativa (accuratezza storica, tono di ospitalità, correttezza linguistica, rispetto dei limiti di conoscenza).
  - Dimostrazione di serving OpenAI-compatible in laboratorio via SGLang Docker (`scripts/serve_sglang_docker.ps1`) e riflessione finale su AI Act e lavoro del professionista turistico.

### 4. Metodologie Didattiche e Inclusione
- **Metodologie:** *Learning by Doing*, *Cooperative Learning* (redazioni tematiche), *Peer Review* incrociata sui file JSONL tra gruppi, *Debriefing* guidato sui risultati del modello.
- **Inclusione (BES/DSA):** Utilizzo di template JSONL pre-strutturati, glossario visivo dei parametri AI, lavoro in coppia (curatore culturale + revisore linguistico/tecnico), validazione automatica con messaggi chiari in italiano.

### 5. Rubrica di Valutazione (Scala 100 punti / Decimi)

| Criterio | Peso | Livello Base (6/10) | Livello Intermedio (7–8/10) | Livello Avanzato (9–10/10) |
| :--- | :---: | :--- | :--- | :--- |
| **Qualità culturale e turistica del dataset** | 30 pt | Informazioni corrette ma generiche | Dettagli territoriali accurati, fonti verificate, tono adeguato | Contenuti ricchi, culturalmente autentici, inclusivi e privi di imprecisioni storiche |
| **Accuratezza multilingua e registro comunicativo** | 25 pt | Traduzioni comprensibili con lievi calchi | Lingua corretta e registro professionale coerente | Mediazione culturale naturale (non traduzione letterale) in almeno 2 lingue UE |
| **Rigore tecnico (schema JSONL e pipeline QLoRA)** | 25 pt | Dataset valido dopo correzioni guidate; esecuzione assistita | Dataset valido al primo controllo; comprensione dei parametri LoRA | Autonomia nella validazione, gestione errori, analisi di *loss* e VRAM |
| **Analisi critica, etica e presentazione finale** | 20 pt | Riconosce differenze base tra pre e post training | Documenta pro/contro, limiti del modello e regole di licenza | Valutazione A/B rigorosa, consapevolezza GDPR/AI Act e proposta migliorativa |
