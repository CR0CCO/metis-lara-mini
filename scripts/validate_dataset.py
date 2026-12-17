#!/usr/bin/env python3
"""Validatore qualità, schema e privacy (anti-PII) per dataset JSONL turistici METIS Lara Mini.

Esempio d'uso:
    python scripts/validate_dataset.py dataset/turismo_basilicata_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_TASKS = {
    "concierge_qa",
    "cultural_translation",
    "tone_rewrite",
    "itinerary_suggestion",
    "accessibility_info",
    "safety_refusal",
}

# Regex conservative per intercettare PII accidentali (email, telefoni, codici fiscali italiani)
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("telefono", re.compile(r"(?<!\d)(?:\+39\s?)?(?:3\d{2}|0\d{1,3})[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\d)")),
    ("codice_fiscale", re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]\d{2}[A-Z]\d{3}[A-Z]\b")),
]


def validate_record(line_no: int, record: Any) -> tuple[list[str], list[str]]:
    """Valida un singolo record JSONL e restituisce (errori, avvisi)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(record, dict):
        return [f"Riga {line_no}: il record deve essere un oggetto JSON."], warnings

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append(f"Riga {line_no}: campo 'messages' mancante o con meno di 2 turni.")
        return errors, warnings

    roles: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"Riga {line_no}, messaggio #{idx}: deve essere un oggetto.")
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in ALLOWED_ROLES:
            errors.append(f"Riga {line_no}, messaggio #{idx}: ruolo non valido '{role}'.")
        else:
            roles.append(role)
        if not isinstance(content, str) or not content.strip():
            errors.append(f"Riga {line_no}, messaggio #{idx}: 'content' vuoto o non stringa.")
            continue

        if len(content.strip()) < 15 and role == "assistant":
            warnings.append(f"Riga {line_no}: risposta 'assistant' molto breve ({len(content.strip())} caratteri).")

        for pii_name, pattern in PII_PATTERNS:
            if pattern.search(content):
                errors.append(
                    f"Riga {line_no}, messaggio #{idx} ({role}): rilevato potenziale PII ({pii_name}). "
                    "Rimuovere dati personali prima del fine-tuning."
                )

    if roles:
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"Riga {line_no}: devono essere presenti almeno un turno 'user' e uno 'assistant'.")
        if roles[-1] != "assistant":
            errors.append(f"Riga {line_no}: l'ultimo turno di 'messages' deve essere 'assistant' (trovato '{roles[-1]}').")
        if "system" in roles and roles[0] != "system":
            warnings.append(f"Riga {line_no}: il turno 'system' dovrebbe essere il primo elemento.")

    metadata = record.get("metadata")
    if metadata is None:
        warnings.append(f"Riga {line_no}: campo opzionale 'metadata' assente (consigliato per tracciabilità UDA).")
    elif not isinstance(metadata, dict):
        errors.append(f"Riga {line_no}: 'metadata' deve essere un oggetto JSON.")
    else:
        task = metadata.get("task")
        if task and task not in ALLOWED_TASKS:
            warnings.append(f"Riga {line_no}: metadata.task='{task}' non rientra nello standard {sorted(ALLOWED_TASKS)}.")

    return errors, warnings


def validate_file(path: Path) -> int:
    if not path.exists():
        print(f"[ERRORE] File non trovato: {path}", file=sys.stderr)
        return 2

    total = 0
    all_errors: list[str] = []
    all_warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_user_prompts: set[str] = set()

    tasks_counter: Counter[str] = Counter()
    langs_out_counter: Counter[str] = Counter()
    territories_counter: Counter[str] = Counter()
    char_lengths: list[int] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total += 1
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                all_errors.append(f"Riga {line_no}: JSON non valido ({exc}).")
                continue

            rec_id = record.get("id")
            if isinstance(rec_id, str):
                if rec_id in seen_ids:
                    all_errors.append(f"Riga {line_no}: id duplicato '{rec_id}'.")
                seen_ids.add(rec_id)

            errs, warns = validate_record(line_no, record)
            all_errors.extend(errs)
            all_warnings.extend(warns)

            messages = record.get("messages", [])
            if isinstance(messages, list):
                total_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
                char_lengths.append(total_chars)
                user_texts = [
                    m.get("content", "").strip().lower()
                    for m in messages
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                if user_texts:
                    key = " || ".join(user_texts)
                    if key in seen_user_prompts:
                        all_warnings.append(f"Riga {line_no}: prompt 'user' duplicato nel dataset.")
                    seen_user_prompts.add(key)

            meta = record.get("metadata")
            if isinstance(meta, dict):
                tasks_counter[str(meta.get("task", "non_specificato"))] += 1
                langs_out_counter[str(meta.get("lang_out", "non_specificata"))] += 1
                territories_counter[str(meta.get("territory", "non_specificato"))] += 1

    print(f"=== Report Validazione Dataset: {path} ===")
    print(f"Record analizzati : {total}")
    if char_lengths:
        avg_chars = sum(char_lengths) / len(char_lengths)
        print(f"Lunghezza media   : {avg_chars:.0f} caratteri (~{avg_chars / 4:.0f} token stimati)")
        print(f"Lunghezza massima : {max(char_lengths)} caratteri (~{max(char_lengths) / 4:.0f} token stimati)")

    if tasks_counter:
        print(f"Distribuzione task       : {dict(tasks_counter)}")
    if langs_out_counter:
        print(f"Lingue output            : {dict(langs_out_counter)}")
    if territories_counter:
        print(f"Territori                : {dict(territories_counter)}")

    if all_warnings:
        print(f"\nAvvisi ({len(all_warnings)}):")
        for w in all_warnings:
            print(f"  [WARN] {w}")

    if all_errors:
        print(f"\nErrori bloccanti ({len(all_errors)}):")
        for e in all_errors:
            print(f"  [ERR]  {e}")
        return 1

    print("\n[OK] Dataset valido e conforme allo schema METIS Lara Mini.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Valida un dataset JSONL turistico per METIS Lara Mini.")
    parser.add_argument("dataset_path", type=Path, help="Percorso al file .jsonl da validare")
    args = parser.parse_args()
    return validate_file(args.dataset_path)


if __name__ == "__main__":
    raise SystemExit(main())
