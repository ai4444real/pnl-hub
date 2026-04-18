import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import requests


NOTION_VERSION = "2022-06-28"


def load_env_file(env_path: str = ".env") -> None:
    """
    Carica variabili da un file .env locale senza dipendenze esterne.
    Le variabili gia' presenti nell'ambiente non vengono sovrascritte.
    """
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

        if not key:
            continue

        if (
            (value.startswith('"') and value.endswith('"'))
            or (value.startswith("'") and value.endswith("'"))
        ):
            value = value[1:-1]

        os.environ.setdefault(key, value)


load_env_file()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Se hai un prompt master preciso, sostituisci questo blocco con il testo esatto.
SYSTEM_PROMPT = """Sei un Master Trainer di PNL (Programmazione Neuro-Linguistica) di altissimo livello. Il tuo compito è generare la scaletta dettagliata per una lezione d'aula, partendo dalla richiesta dell'utente.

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


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Variabile d'ambiente mancante: {name}")
    return value


NOTION_TOKEN = require_env("NOTION_TOKEN")
CONCEPTS_DB_ID = require_env("CONCEPTS_DB_ID")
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


def notion_request(method: str, url: str, payload: Optional[dict] = None) -> dict:
    response = requests.request(method, url, headers=NOTION_HEADERS, json=payload, timeout=60)

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore Notion API ({response.status_code}): {response.text}") from exc

    return response.json()


def retrieve_all_block_children(block_id: str) -> List[dict]:
    """
    Legge tutti i child blocks di una pagina/blocco con paginazione.
    """
    url = f"https://api.notion.com/v1/blocks/{block_id}/children"
    blocks: List[dict] = []
    next_cursor = None

    while True:
        params = {"page_size": 100}
        if next_cursor:
            params["start_cursor"] = next_cursor

        response = requests.get(url, headers=NOTION_HEADERS, params=params, timeout=60)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise RuntimeError(
                f"Errore Notion API ({response.status_code}) nel recupero dei blocchi prompt: {response.text}"
            ) from exc

        data = response.json()
        blocks.extend(data.get("results", []))

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    return blocks


def rich_text_to_plain_text(items: List[dict]) -> str:
    return "".join(item.get("plain_text", "") for item in items).strip()


def block_to_prompt_lines(block: dict, indent: int = 0) -> List[str]:
    """
    Converte i blocchi Notion piu' comuni in testo utile per il system prompt.
    """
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
    elif block_type == "quote":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    elif block_type == "callout":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    elif block_type == "toggle":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    elif block_type == "code":
        text = rich_text_to_plain_text(block_data.get("rich_text", []))
    else:
        text = ""

    lines: List[str] = []
    if text:
        lines.append(("  " * indent) + prefix + text)

    if block.get("has_children"):
        for child in retrieve_all_block_children(block["id"]):
            lines.extend(block_to_prompt_lines(child, indent + 1))

    return lines


def load_system_prompt() -> str:
    """
    Se PROMPT_PAGE_ID e' valorizzato, legge il prompt da Notion.
    Altrimenti usa il prompt locale nel file.
    """
    if not PROMPT_PAGE_ID:
        return SYSTEM_PROMPT

    print("Lettura del system prompt da Notion...")
    blocks = retrieve_all_block_children(PROMPT_PAGE_ID)

    lines: List[str] = []
    unsupported_types = set()
    for block in blocks:
        lines.extend(block_to_prompt_lines(block))
        if not block_to_prompt_lines(block):
            unsupported_types.add(block.get("type", "unknown"))

    prompt_from_notion = "\n".join(line for line in lines if line.strip()).strip()
    if not prompt_from_notion:
        detail = ""
        if unsupported_types:
            detail = f" Tipi blocco trovati ma non letti: {', '.join(sorted(unsupported_types))}."
        raise RuntimeError(
            "La pagina Notion del prompt non contiene testo leggibile nei tipi di blocco supportati."
            + detail
        )

    preview = prompt_from_notion.replace("\n", " ")[:200]
    print(f"System prompt caricato da Notion: {preview}...")

    return prompt_from_notion


def openai_chat_completion(topic: str, knowledge_base: dict) -> str:
    """
    Usa la Chat Completions API con un modello moderno di default.
    Se vuoi forzare un altro modello, imposta OPENAI_MODEL nell'ambiente.
    """
    url = "https://api.openai.com/v1/chat/completions"

    user_prompt = (
        f"Argomento richiesto: {topic}\n\n"
        "Knowledge base in JSON:\n"
        f"{json.dumps(knowledge_base, ensure_ascii=False, indent=2)}"
    )
    system_prompt = load_system_prompt()

    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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


def get_title_property_name(database_id: str) -> str:
    url = f"https://api.notion.com/v1/databases/{database_id}"
    database = notion_request("GET", url)

    for property_name, property_data in database.get("properties", {}).items():
        if property_data.get("type") == "title":
            return property_name

    raise RuntimeError(f"Nessuna property di tipo 'title' trovata per il database {database_id}.")


def extract_title_plain_text(page: dict, title_property_name: str) -> Optional[str]:
    title_array = (
        page.get("properties", {})
        .get(title_property_name, {})
        .get("title", [])
    )

    if not title_array:
        return None

    plain_text = "".join(item.get("plain_text", "") for item in title_array).strip()
    return plain_text or None


def extract_rich_text_plain_text(page: dict, property_name: str) -> str:
    rich_text_array = (
        page.get("properties", {})
        .get(property_name, {})
        .get("rich_text", [])
    )
    return "".join(item.get("plain_text", "") for item in rich_text_array).strip()


def extract_select_name(page: dict, property_name: str) -> str:
    select_value = (
        page.get("properties", {})
        .get(property_name, {})
        .get("select")
    )
    if not select_value:
        return ""
    return select_value.get("name", "")


def query_all_pages(database_id: str) -> List[dict]:
    url = f"https://api.notion.com/v1/databases/{database_id}/query"
    pages: List[dict] = []
    next_cursor = None

    while True:
        payload = {"page_size": 100}
        if next_cursor:
            payload["start_cursor"] = next_cursor

        data = notion_request("POST", url, payload)
        pages.extend(data.get("results", []))

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    return pages


def fetch_concepts() -> Dict[str, str]:
    print("Lettura del Concepts DB...")
    title_property_name = get_title_property_name(CONCEPTS_DB_ID)
    pages = query_all_pages(CONCEPTS_DB_ID)

    concepts_by_id: Dict[str, str] = {}
    for page in pages:
        title = extract_title_plain_text(page, title_property_name)
        if title:
            concepts_by_id[page["id"]] = title

    print(f"Concetti letti: {len(concepts_by_id)}")
    return concepts_by_id


def fetch_exercises(concepts_by_id: Dict[str, str]) -> List[dict]:
    print("Lettura dell'Exercises DB...")
    title_property_name = get_title_property_name(EXERCISES_DB_ID)
    pages = query_all_pages(EXERCISES_DB_ID)

    exercises = []
    for page in pages:
        relation_items = (
            page.get("properties", {})
            .get("Concetti Teorici", {})
            .get("relation", [])
        )
        linked_concepts = [
            concepts_by_id[relation_item["id"]]
            for relation_item in relation_items
            if relation_item["id"] in concepts_by_id
        ]

        exercises.append(
            {
                "nome": extract_title_plain_text(page, title_property_name) or "",
                "livello": extract_select_name(page, "Livello"),
                "fasi": extract_rich_text_plain_text(page, "Fasi Step-by-Step"),
                "concetti_collegati": linked_concepts,
            }
        )

    print(f"Esercizi letti: {len(exercises)}")
    return exercises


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
    """
    Conversione essenziale:
    - #, ##, ### -> headings
    - -, * -> bulleted list
    - tutto il resto -> paragraph
    """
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


def create_lesson_plan_page(topic: str, markdown_content: str) -> str:
    print("Salvataggio della lezione nel Lesson Plans DB...")
    title_property_name = get_title_property_name(LESSON_PLANS_DB_ID)
    blocks = markdown_to_notion_blocks(markdown_content)

    if not blocks:
        raise RuntimeError("La conversione Markdown -> blocchi Notion ha prodotto 0 blocchi.")

    url = "https://api.notion.com/v1/pages"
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

    page = notion_request("POST", url, payload)

    if len(blocks) > 100:
        append_blocks_to_page(page["id"], blocks[100:])

    return page["url"]


def append_blocks_to_page(page_id: str, blocks: List[dict]) -> None:
    """
    L'API Notion accetta un massimo di 100 child blocks per chiamata.
    """
    url = f"https://api.notion.com/v1/blocks/{page_id}/children"

    for start in range(0, len(blocks), 100):
        chunk = blocks[start:start + 100]
        notion_request("PATCH", url, {"children": chunk})


def build_knowledge_base(topic: str) -> dict:
    concepts_by_id = fetch_concepts()
    exercises = fetch_exercises(concepts_by_id)

    return {
        "topic_requested": topic,
        "concepts": sorted(concepts_by_id.values()),
        "exercises": exercises,
    }


def main() -> None:
    topic = input("Su quale argomento vuoi generare la lezione di oggi? ").strip()
    if not topic:
        raise RuntimeError("Devi inserire un argomento valido.")

    knowledge_base = build_knowledge_base(topic)
    print("Generazione della lezione con OpenAI...")
    lesson_markdown = openai_chat_completion(topic, knowledge_base)

    page_url = create_lesson_plan_page(topic, lesson_markdown)

    print("\nLezione generata con successo.")
    print(f"Pagina creata: {page_url}")


if __name__ == "__main__":
    main()
