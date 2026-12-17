# Formato Dataset JSONL Turistico Multilingua — METIS Lara Mini

Questo documento definisce lo standard ufficiale dei file `.jsonl` (*JSON Lines*) utilizzati nei laboratori di fine-tuning SFT/QLoRA su **`translated/Lara-4-Mini-Base`** presso l'**I.I.S. Bernalda - Ferrandina**.

---

## 1. Struttura di Ogni Riga (Record JSONL)

Ogni riga del file deve essere un oggetto JSON valido su **una singola riga** (senza ritorni a capo non escapati), codificato in **UTF-8**.

```json
{
  "id": "metis-tur-001",
  "messages": [
    {
      "role": "system",
      "content": "Sei il concierge culturale multilingua del laboratorio METIS (Basilicata Ionica, Bernalda, Metaponto e Matera). Rispondi con tono accogliente, accurato e rispettoso della cultura locale."
    },
    {
      "role": "user",
      "content": "Domanda o richiesta di traduzione/accoglienza del visitatore..."
    },
    {
      "role": "assistant",
      "content": "Risposta curata, storicamente verificata e nella lingua richiesta..."
    }
  ],
  "metadata": {
    "task": "concierge_qa",
    "lang_in": "it",
    "lang_out": "it",
    "territory": "Metaponto",
    "topic": "archeologia",
    "author_group": "Classe_4AT_Gruppo1"
  }
}
```

### Campi Obbligatori
- **`messages`** (`array`, obbligatorio): sequenza ordinata di turni conversazionali compatibile con `TRL SFTTrainer` e i formati chat OpenAI/Hugging Face:
  1. `system` *(consigliato come primo elemento)*: definisce ruolo, tono e perimetro geografico del concierge.
  2. `user` *(obbligatorio)*: richiesta del turista, domanda FAQ, testo da tradurre o riscrivere.
  3. `assistant` *(obbligatorio)*: risposta modello che l'AI imparerà a generare.
  - Sono ammessi anche dialoghi multi-turno (`user` → `assistant` → `user` → `assistant`), purché terminino sempre con un turno `assistant`.

### Campi Opzionali (Raccomandati per Didattica e Tracciabilità)
- **`id`** (`string`): identificativo univoco del record (es. `metis-tur-001`).
- **`metadata`** (`object`): ignorato durante il calcolo della loss, ma utilizzato da `scripts/validate_dataset.py` per statistiche di bilanciamento della classe:
  - `task`: uno tra `concierge_qa`, `cultural_translation`, `tone_rewrite`, `itinerary_suggestion`, `accessibility_info`, `safety_refusal`.
  - `lang_in` / `lang_out`: codici ISO 639-1 (`it`, `en`, `fr`, `de`, `es`, ecc.).
  - `territory`: es. `Bernalda`, `Metaponto`, `Matera`, `Costa Ionica`, `Basilicata`.
  - `topic`: es. `archeologia`, `borghi`, `enogastronomia`, `mobilita`, `accessibilita`, `ospitalita`.
  - `author_group`: nome del gruppo studenti/classe per la valutazione UDA.

---

## 2. Regole di Qualità e Conformità (Checklist Studenti)

1. **Accuratezza verificata:** non inventare orari di apertura precisi o tariffe soggette a variazione stagionale; invita sempre il visitatore a verificare gli orari aggiornati sui canali ufficiali (es. Direzione Regionale Musei Basilicata / Comune).
2. **Mediazione culturale (non traduzione letterale):** quando traduci verso EN/FR/DE/ES, spiega brevemente termini identitari locali (es. *Sassi*, *Tavole Palatine*, *cruschi*, *pane di Matera IGP*) invece di tradurli meccanicamente.
3. **Anti-Allucinazione (`safety_refusal`):** includi almeno il 5–10% di esempi in cui l'utente chiede informazioni non verificabili in tempo reale (es. disponibilità camere di oggi, meteo di domani, prezzi biglietti in diretta) e l'assistente spiega cortesemente come verificarle.
4. **Zero PII (GDPR):** non inserire mai nomi reali di persone private, indirizzi email personali, numeri di telefono privati o codici fiscali.
5. **Validazione obbligatoria:** prima di lanciare il fine-tuning, esegui sempre:
   ```powershell
   python scripts/validate_dataset.py dataset/turismo_basilicata_sample.jsonl
   ```

---

## 3. File Presenti in Questa Cartella
- `turismo_basilicata_sample.jsonl`: set di addestramento dimostrativo (12 esempi multilingua IT/EN/FR/DE/ES).
- `turismo_basilicata_eval.jsonl`: set di validazione dimostrativo (4 esempi).
