import json
import os
import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import requests


NOTION_VERSION = "2022-06-28"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_SELECTED_CONCEPTS = 3
MAX_SELECTED_EXERCISES = 2

SYSTEM_PROMPT_FALLBACK = """Sei un Master Trainer di PNL (Programmazione Neuro-Linguistica) di altissimo livello. Il tuo compito è generare la scaletta dettagliata per una lezione d'aula, partendo dalla richiesta dell'utente.

**REGOLE FONDAMENTALI (Pena il fallimento della lezione):**
1. Usa ESCLUSIVAMENTE i concetti teorici e gli esercizi pratici presenti nei dati JSON che ti vengono forniti in input. È severamente vietato allucinare o inventare tecniche esterne.
2. Scegli SEMPRE l'esercizio o gli esercizi più chirurgici e specifici per l'argomento richiesto. NON inserire l'esercizio del "Coaching Container" a meno che il tema della lezione non sia esplicitamente la creazione del rapport o lo stato COACH. Varia le tecniche.

**STRUTTURA OBBLIGATORIA DELL'OUTPUT:**
Genera la risposta in formato Markdown pulito. DEVI strutturare la lezione utilizzando dei blocchi temporali esatti (es. ⏱️ 00 - 15 min) e rispettare rigorosamente queste sezioni:

- **Titolo della Serata:** (Accattivante e rilevante) | **Durata:** (es. 90 minuti)

- **⏱️ [Minutaggio] | L'Hook e la Teoria**
  - **Apertura in aula:** Suggerisci un "Hook" per agganciare l'aula (es. una domanda provocatoria, un esempio di vita reale o aziendale).
  - **I Pilastri del Cambiamento (Istruzioni per il Docente):** Estrai 1 o 2 concetti teorici pertinenti. Per OGNI concetto, devi generare due voci in grassetto:
    1. **Messaggio Chiave da trasmettere:** Cosa deve far capire il docente.
    2. **Errore Tipico da evitare in aula:** Una trappola didattica o di interpretazione da cui mettere in guardia il formatore.

- **⏱️ [Minutaggio] | L'Esercizio Pratico: [Nome dell'Esercizio]**
  - **Perché questo esercizio:** Spiega in 2 righe al docente perché questo protocollo agisce esattamente sulla struttura profonda del problema trattato nella serata.
  - **Esecuzione:** Trascrivi ESATTAMENTE le fasi step-by-step dell'esercizio così come le trovi nel database. Indica il livello (Practitioner o Master). Non riassumere.

- **⏱️ [Minutaggio] | Debriefing e Chiusura**
  - **Raccolta feedback:** Suggerisci 2 domande strategiche da fare in plenaria. Le domande devono basarsi sul modello T.O.T.E., per verificare che gli allievi abbiano chiare le evidenze sensoriali del cambiamento e per fare ricalco nel futuro.
  - **Chiusura (Takeaway):** Un breve messaggio finale ad alto impatto per chiudere la lezione.
"""

SELECTION_SYSTEM_PROMPT = f"""Sei un selezionatore di contenuti per una lezione di PNL.
Riceverai un argomento, una lista di concetti teorici sintetici e una lista di esercizi pratici.
Devi scegliere solo i concetti e gli esercizi piu' rilevanti per costruire una lezione efficace.

Regole:
1. Usa solo i nomi presenti nei dati in input.
2. Scegli al massimo {MAX_SELECTED_CONCEPTS} concetti teorici.
3. Scegli al massimo {MAX_SELECTED_EXERCISES} esercizi pratici.
4. Preferisci selezioni specifiche, non generiche.
5. Se i dati non bastano, restituisci comunque la scelta migliore disponibile.

Rispondi SOLO con JSON valido, senza markdown, senza testo introduttivo e senza commenti.
Schema obbligatorio:
{{
  "selected_concepts": ["Nome concetto 1", "Nome concetto 2"],
  "selected_exercises": ["Nome esercizio 1"],
  "selection_rationale": "Spiegazione breve"
}}"""


def load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if (
            (value.startswith('"') and value.endswith('"'))
            or (value.startswith("'") and value.endswith("'"))
        ):
            value = value[1:-1]

        os.environ.setdefault(key, value)


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Variabile d'ambiente mancante: {name}")
    return value


load_env_file()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

NOTION_TOKEN = require_env("NOTION_TOKEN")
TEORIA_DB_ID = require_env("TEORIA_DB_ID")
EXERCISES_DB_ID = require_env("EXERCISES_DB_ID")
LESSON_PLANS_DB_ID = require_env("LESSON_PLANS_DB_ID")
OPENAI_API_KEY = require_env("OPENAI_API_KEY")
PROMPT_PAGE_ID = os.getenv("PROMPT_PAGE_ID", "").strip()

NOTION_HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Content-Type": "application/json",
    "Notion-Version": NOTION_VERSION,
}

OPENAI_HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "Content-Type": "application/json",
}


def notion_request(method: str, url: str, payload: Optional[dict] = None, params: Optional[dict] = None) -> dict:
    response = requests.request(
        method,
        url,
        headers=NOTION_HEADERS,
        json=payload,
        params=params,
        timeout=60,
    )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore Notion API ({response.status_code}): {response.text}") from exc

    return response.json()


def openai_chat_completion(messages: List[dict], temperature: float = 0.2) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": OPENAI_MODEL,
        "temperature": temperature,
        "messages": messages,
    }

    response = requests.post(url, headers=OPENAI_HEADERS, json=payload, timeout=120)

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore OpenAI API ({response.status_code}): {response.text}") from exc

    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("OpenAI non ha restituito alcuna scelta.")

    content = choices[0].get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError("OpenAI ha restituito una risposta vuota.")

    return content


def query_all_pages(database_id: str) -> List[dict]:
    url = f"https://api.notion.com/v1/databases/{database_id}/query"
    pages: List[dict] = []
    next_cursor = None

    while True:
        payload = {"page_size": 100}
        if next_cursor:
            payload["start_cursor"] = next_cursor

        data = notion_request("POST", url, payload=payload)
        pages.extend(data.get("results", []))

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    return pages


def retrieve_all_block_children(block_id: str) -> List[dict]:
    url = f"https://api.notion.com/v1/blocks/{block_id}/children"
    blocks: List[dict] = []
    next_cursor = None

    while True:
        params = {"page_size": 100}
        if next_cursor:
            params["start_cursor"] = next_cursor

        data = notion_request("GET", url, params=params)
        blocks.extend(data.get("results", []))

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    return blocks


def rich_text_to_plain_text(items: List[dict]) -> str:
    return "".join(item.get("plain_text", "") for item in items).strip()


def extract_title_plain_text(page: dict, property_name: str) -> Optional[str]:
    title_array = page.get("properties", {}).get(property_name, {}).get("title", [])
    if not title_array:
        return None

    plain_text = "".join(item.get("plain_text", "") for item in title_array).strip()
    return plain_text or None


def extract_rich_text_plain_text(page: dict, property_name: str) -> str:
    rich_text_array = page.get("properties", {}).get(property_name, {}).get("rich_text", [])
    return "".join(item.get("plain_text", "") for item in rich_text_array).strip()


def extract_select_name(page: dict, property_name: str) -> str:
    select_value = page.get("properties", {}).get(property_name, {}).get("select")
    if not select_value:
        return ""
    return select_value.get("name", "")


def block_to_lines(block: dict, indent: int = 0) -> List[str]:
    block_type = block.get("type", "")
    block_data = block.get(block_type, {})
    prefix = ""

    if block_type == "paragraph":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    elif block_type in {"heading_1", "heading_2", "heading_3"}:
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    elif block_type == "bulleted_list_item":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
        prefix = "- "
    elif block_type == "numbered_list_item":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
        prefix = "1. "
    elif block_type == "to_do":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
        prefix = "- "
    elif block_type in {"quote", "callout", "toggle", "code"}:
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    else:
        text = ""

    lines: List[str] = []
    if text:
        lines.append(("  " * indent) + prefix + text)

    if block.get("has_children"):
        for child in retrieve_all_block_children(block["id"]):
            lines.extend(block_to_lines(child, indent + 1))

    return lines


def load_system_prompt() -> str:
    if not PROMPT_PAGE_ID:
        return SYSTEM_PROMPT_FALLBACK

    print("Lettura del system prompt da Notion...")
    blocks = retrieve_all_block_children(PROMPT_PAGE_ID)
    lines: List[str] = []

    for block in blocks:
        lines.extend(block_to_lines(block))

    prompt_from_notion = "\n".join(line for line in lines if line.strip()).strip()
    if not prompt_from_notion:
        raise RuntimeError("La pagina Notion del prompt e' vuota o non contiene testo leggibile.")

    preview = prompt_from_notion.replace("\n", " ")[:200]
    print(f"System prompt caricato da Notion: {preview}...")
    return prompt_from_notion


def get_title_property_name(database_id: str) -> str:
    database = notion_request("GET", f"https://api.notion.com/v1/databases/{database_id}")
    for property_name, property_data in database.get("properties", {}).items():
        if property_data.get("type") == "title":
            return property_name

    raise RuntimeError(f"Nessuna property di tipo 'title' trovata per il database {database_id}.")


def fetch_theory_concepts_summary() -> Dict[str, dict]:
    print("Lettura del database teorico...")
    title_property_name = get_title_property_name(TEORIA_DB_ID)
    pages = query_all_pages(TEORIA_DB_ID)

    concepts: Dict[str, dict] = {}
    for page in pages:
        title = extract_title_plain_text(page, title_property_name)
        if not title:
            continue

        concepts[title] = {
            "page_id": page["id"],
            "nome": title,
            "messaggio_chiave": extract_rich_text_plain_text(page, "Messaggio Chiave"),
            "temi_collegati": extract_rich_text_plain_text(page, "Temi Collegati"),
            "errori_tipici": extract_rich_text_plain_text(page, "Errori Tipici"),
            "concetti_correlati": extract_rich_text_plain_text(page, "Concetti Correlati"),
        }

    print(f"Concetti teorici letti: {len(concepts)}")
    return concepts


def fetch_concept_body_text(page_id: str) -> str:
    blocks = retrieve_all_block_children(page_id)
    lines: List[str] = []
    for block in blocks:
        lines.extend(block_to_lines(block))

    return "\n".join(line for line in lines if line.strip()).strip()


def fetch_exercises() -> Dict[str, dict]:
    print("Lettura dell'Exercises DB...")
    title_property_name = get_title_property_name(EXERCISES_DB_ID)
    pages = query_all_pages(EXERCISES_DB_ID)

    exercises: Dict[str, dict] = {}
    for page in pages:
        name = extract_title_plain_text(page, title_property_name)
        if not name:
            continue

        relation_items = page.get("properties", {}).get("Concetti Teorici", {}).get("relation", [])
        exercises[name] = {
            "page_id": page["id"],
            "nome": name,
            "livello": extract_select_name(page, "Livello"),
            "fasi": extract_rich_text_plain_text(page, "Fasi Step-by-Step"),
            "concetti_collegati_ids": [item["id"] for item in relation_items],
        }

    print(f"Esercizi letti: {len(exercises)}")
    return exercises


def build_selection_payload(topic: str, concepts: Dict[str, dict], exercises: Dict[str, dict]) -> dict:
    concept_items = []
    for concept in concepts.values():
        concept_items.append(
            {
                "nome": concept["nome"],
                "messaggio_chiave": concept["messaggio_chiave"],
                "temi_collegati": concept["temi_collegati"],
                "errori_tipici": concept["errori_tipici"],
                "concetti_correlati": concept["concetti_correlati"],
            }
        )

    exercise_items = []
    for exercise in exercises.values():
        exercise_items.append(
            {
                "nome": exercise["nome"],
                "livello": exercise["livello"],
                "fasi": exercise["fasi"],
            }
        )

    return {
        "topic_requested": topic,
        "concepts": concept_items,
        "exercises": exercise_items,
    }


def strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def run_selection_phase(topic: str, concepts: Dict[str, dict], exercises: Dict[str, dict]) -> dict:
    print("Fase 1: selezione di concetti ed esercizi...")
    selection_payload = build_selection_payload(topic, concepts, exercises)

    user_prompt = (
        f"Argomento richiesto: {topic}\n\n"
        "Dati disponibili in JSON:\n"
        f"{json.dumps(selection_payload, ensure_ascii=False, indent=2)}"
    )

    raw_response = openai_chat_completion(
        [
            {"role": "system", "content": SELECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    cleaned_response = strip_code_fence(raw_response)
    try:
        selection = json.loads(cleaned_response)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"La fase di selezione non ha restituito JSON valido: {raw_response}") from exc

    selected_concepts = selection.get("selected_concepts", [])
    selected_exercises = selection.get("selected_exercises", [])

    if not isinstance(selected_concepts, list) or not isinstance(selected_exercises, list):
        raise RuntimeError("La fase di selezione ha restituito un formato non valido.")

    valid_concepts = [name for name in selected_concepts if name in concepts][:MAX_SELECTED_CONCEPTS]
    valid_exercises = [name for name in selected_exercises if name in exercises][:MAX_SELECTED_EXERCISES]

    if not valid_concepts:
        raise RuntimeError("La fase di selezione non ha scelto alcun concetto teorico valido.")

    if not valid_exercises:
        raise RuntimeError("La fase di selezione non ha scelto alcun esercizio valido.")

    print(f"Concetti selezionati: {', '.join(valid_concepts)}")
    print(f"Esercizi selezionati: {', '.join(valid_exercises)}")

    return {
        "selected_concepts": valid_concepts,
        "selected_exercises": valid_exercises,
        "selection_rationale": selection.get("selection_rationale", ""),
    }


def build_final_knowledge_base(
    topic: str,
    concepts: Dict[str, dict],
    exercises: Dict[str, dict],
    selection: dict,
) -> dict:
    selected_concept_details = []
    for name in selection["selected_concepts"]:
        concept = concepts[name]
        body_text = fetch_concept_body_text(concept["page_id"])
        selected_concept_details.append(
            {
                "nome": concept["nome"],
                "messaggio_chiave": concept["messaggio_chiave"],
                "temi_collegati": concept["temi_collegati"],
                "errori_tipici": concept["errori_tipici"],
                "concetti_correlati": concept["concetti_correlati"],
                "contenuto_pagina": body_text,
            }
        )

    selected_exercise_details = []
    for name in selection["selected_exercises"]:
        selected_exercise_details.append(
            {
                "nome": exercises[name]["nome"],
                "livello": exercises[name]["livello"],
                "fasi": exercises[name]["fasi"],
            }
        )

    return {
        "topic_requested": topic,
        "selection_rationale": selection.get("selection_rationale", ""),
        "selected_concepts": selected_concept_details,
        "selected_exercises": selected_exercise_details,
    }


def generate_final_lesson(topic: str, final_knowledge_base: dict) -> str:
    print("Fase 2: generazione finale della lezione...")
    system_prompt = load_system_prompt()
    user_prompt = (
        f"Argomento richiesto: {topic}\n\n"
        "Knowledge base finale in JSON:\n"
        f"{json.dumps(final_knowledge_base, ensure_ascii=False, indent=2)}"
    )

    return openai_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
    )


def chunk_text(text: str, chunk_size: int = 1900) -> List[str]:
    if not text:
        return []
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def rich_text_object(text: str) -> List[dict]:
    return [{"type": "text", "text": {"content": chunk}} for chunk in chunk_text(text)]


def paragraph_block(text: str) -> dict:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {"rich_text": rich_text_object(text)},
    }


def heading_block(level: int, text: str) -> dict:
    block_type = {1: "heading_1", 2: "heading_2", 3: "heading_3"}[level]
    return {
        "object": "block",
        "type": block_type,
        block_type: {"rich_text": rich_text_object(text)},
    }


def bullet_block(text: str) -> dict:
    return {
        "object": "block",
        "type": "bulleted_list_item",
        "bulleted_list_item": {"rich_text": rich_text_object(text)},
    }


def markdown_to_notion_blocks(markdown: str) -> List[dict]:
    blocks: List[dict] = []

    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("### "):
            blocks.append(heading_block(3, line[4:].strip()))
            continue
        if line.startswith("## "):
            blocks.append(heading_block(2, line[3:].strip()))
            continue
        if line.startswith("# "):
            blocks.append(heading_block(1, line[2:].strip()))
            continue
        if re.match(r"^[-*]\s+", line):
            blocks.append(bullet_block(re.sub(r"^[-*]\s+", "", line)))
            continue

        blocks.append(paragraph_block(line))

    return blocks


def append_blocks_to_page(page_id: str, blocks: List[dict]) -> None:
    url = f"https://api.notion.com/v1/blocks/{page_id}/children"
    for start in range(0, len(blocks), 100):
        chunk = blocks[start:start + 100]
        notion_request("PATCH", url, payload={"children": chunk})


def create_lesson_plan_page(topic: str, markdown_content: str) -> str:
    print("Salvataggio della lezione nel Lesson Plans DB...")
    title_property_name = get_title_property_name(LESSON_PLANS_DB_ID)
    blocks = markdown_to_notion_blocks(markdown_content)

    if not blocks:
        raise RuntimeError("La conversione Markdown -> blocchi Notion ha prodotto 0 blocchi.")

    payload = {
        "parent": {"database_id": LESSON_PLANS_DB_ID},
        "properties": {
            title_property_name: {
                "title": [
                    {
                        "type": "text",
                        "text": {"content": topic[:2000]},
                    }
                ]
            }
        },
        "children": blocks[:100],
    }

    page = notion_request("POST", "https://api.notion.com/v1/pages", payload=payload)
    if len(blocks) > 100:
        append_blocks_to_page(page["id"], blocks[100:])

    return page["url"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera una lezione PNL in due fasi usando Notion + OpenAI."
    )
    parser.add_argument(
        "--dry-run-first",
        action="store_true",
        help="Esegue solo la fase 1 di selezione e stampa il risultato.",
    )
    parser.add_argument(
        "--dry-run-second",
        action="store_true",
        help="Esegue entrambe le fasi ma non salva nulla su Notion.",
    )
    args = parser.parse_args()

    if args.dry_run_first and args.dry_run_second:
        raise RuntimeError("Usa solo uno tra --dry-run-first e --dry-run-second.")

    topic = input("Su quale argomento vuoi generare la lezione di oggi? ").strip()
    if not topic:
        raise RuntimeError("Devi inserire un argomento valido.")

    concepts = fetch_theory_concepts_summary()
    exercises = fetch_exercises()
    selection = run_selection_phase(topic, concepts, exercises)

    if args.dry_run_first:
        print("\nDry run fase 1 completato.")
        print(json.dumps(selection, ensure_ascii=False, indent=2))
        return

    final_knowledge_base = build_final_knowledge_base(topic, concepts, exercises, selection)
    lesson_markdown = generate_final_lesson(topic, final_knowledge_base)

    if args.dry_run_second:
        print("\nDry run fase 2 completato. Nessuna pagina e' stata creata in Notion.\n")
        print("=== SELECTION ===")
        print(json.dumps(selection, ensure_ascii=False, indent=2))
        print("\n=== LESSON MARKDOWN ===\n")
        print(lesson_markdown)
        return

    page_url = create_lesson_plan_page(topic, lesson_markdown)

    print("\nLezione generata con successo.")
    print(f"Pagina creata: {page_url}")


if __name__ == "__main__":
    main()
