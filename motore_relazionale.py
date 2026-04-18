import time
import os
from pathlib import Path
from typing import Dict, List, Optional

import requests

from dati_keypoints_10 import esercizi_pnl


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

# ==========================================
# CONFIGURAZIONE NOTION
# ==========================================
# Inserisci qui i tuoi valori reali.
NOTION_TOKEN    = require_env("NOTION_TOKEN")
PAGE_ID         = require_env("EXERCISES_DB_PARENT_PAGE_ID")
DB_CONCETTI_ID  = require_env("CONCEPTS_DB_ID")
DB_ESERCIZI_ID  = require_env("EXERCISES_DB_ID")

# Questa versione mantiene la compatibilita' con l'API classica dei database.
NOTION_VERSION = "2022-06-28"

HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Content-Type": "application/json",
    "Notion-Version": NOTION_VERSION,
}


def notion_request(method: str, url: str, payload: Optional[dict] = None) -> dict:
    """Esegue una richiesta verso Notion e restituisce il JSON oppure alza un errore utile."""
    response = requests.request(method, url, headers=HEADERS, json=payload, timeout=30)

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore Notion API ({response.status_code}): {response.text}") from exc

    return response.json()


def get_title_property_name(database_id: str) -> str:
    """
    Recupera il nome della property di tipo `title` dal database dei concetti.
    Questo evita assunzioni rigide come usare sempre 'Nome'.
    """
    url = f"https://api.notion.com/v1/databases/{database_id}"
    database = notion_request("GET", url)

    for property_name, property_data in database.get("properties", {}).items():
        if property_data.get("type") == "title":
            return property_name

    raise RuntimeError("Nessuna property di tipo 'title' trovata nel database dei concetti.")


def extract_title_plain_text(page: dict, title_property_name: str) -> Optional[str]:
    """
    Estrae il testo plain text dalla property title.

    La Notion API restituisce `title` come lista di rich_text objects.
    Per evitare l'errore:
    TypeError: list indices must be integers or slices, not str
    bisogna prima leggere l'array e poi i suoi elementi.
    """
    title_array = (
        page.get("properties", {})
        .get(title_property_name, {})
        .get("title", [])
    )

    if not title_array:
        return None

    plain_text = "".join(item.get("plain_text", "") for item in title_array).strip()
    return plain_text or None


def get_concept_mapping() -> Dict[str, str]:
    """
    Legge tutte le pagine del database concetti e costruisce:
    'Titolo Concetto' -> 'Page ID'
    """
    print("Scansione del database dei concetti in corso...")

    title_property_name = get_title_property_name(DB_CONCETTI_ID)
    url = f"https://api.notion.com/v1/databases/{DB_CONCETTI_ID}/query"

    mapping: Dict[str, str] = {}
    next_cursor = None

    while True:
        payload = {"page_size": 100}
        if next_cursor:
            payload["start_cursor"] = next_cursor

        data = notion_request("POST", url, payload)

        for page in data.get("results", []):
            concept_title = extract_title_plain_text(page, title_property_name)
            if concept_title:
                mapping[concept_title] = page["id"]

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    print(f"Mappatura completata: {len(mapping)} concetti trovati.")
    return mapping


def get_existing_exercise_titles(database_id: str) -> set[str]:
    """
    Legge gli esercizi gia' presenti nel database per evitare duplicati
    quando gli inserimenti arrivano a batch.
    """
    print("Lettura degli esercizi gia' presenti nel database...")

    title_property_name = get_title_property_name(database_id)
    url = f"https://api.notion.com/v1/databases/{database_id}/query"
    titles: set[str] = set()
    next_cursor = None

    while True:
        payload = {"page_size": 100}
        if next_cursor:
            payload["start_cursor"] = next_cursor

        data = notion_request("POST", url, payload)

        for page in data.get("results", []):
            exercise_title = extract_title_plain_text(page, title_property_name)
            if exercise_title:
                titles.add(exercise_title)

        if not data.get("has_more"):
            break

        next_cursor = data.get("next_cursor")

    print(f"Trovati {len(titles)} esercizi gia' presenti.")
    return titles


def build_rich_text_blocks(text: str, chunk_size: int = 1900) -> List[dict]:
    """
    Suddivide il testo in blocchi rich_text compatibili con i limiti Notion.
    """
    if not text:
        return []

    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    return [{"type": "text", "text": {"content": chunk}} for chunk in chunks]


def add_exercise(db_id: str, esercizio: dict, concept_mapping: Dict[str, str]) -> None:
    """Inserisce un esercizio nel DB B e collega i concetti teorici esistenti."""
    url = "https://api.notion.com/v1/pages"

    related_pages = []
    missing_concepts = []

    for concetto in esercizio.get("concetti_chiave", []):
        page_id = concept_mapping.get(concetto)
        if page_id:
            related_pages.append({"id": page_id})
        else:
            missing_concepts.append(concetto)

    payload = {
        "parent": {"database_id": db_id},
        "properties": {
            "Nome Esercizio": {
                "title": [
                    {
                        "type": "text",
                        "text": {"content": esercizio["nome"]},
                    }
                ]
            },
            "Livello": {"select": {"name": esercizio["livello"]}},
            "Fasi Step-by-Step": {
                "rich_text": build_rich_text_blocks(esercizio["fasi"])
            },
            "Concetti Teorici": {"relation": related_pages},
        },
    }

    notion_request("POST", url, payload)

    print(f"Inserito: {esercizio['nome']}")
    if missing_concepts:
        print(f"  Concetti non trovati nel DB Concetti: {', '.join(missing_concepts)}")


def main() -> None:
    concept_mapping = get_concept_mapping()
    if not concept_mapping:
        raise RuntimeError("La mappatura dei concetti e' vuota. Controlla accessi e contenuti.")

    existing_titles = get_existing_exercise_titles(DB_ESERCIZI_ID)

    print(f"Inserimento di {len(esercizi_pnl)} esercizi in corso...")
    for esercizio in esercizi_pnl:
        if esercizio["nome"] in existing_titles:
            print(f"Saltato: {esercizio['nome']} (gia' presente)")
            continue

        add_exercise(DB_ESERCIZI_ID, esercizio, concept_mapping)
        existing_titles.add(esercizio["nome"])
        time.sleep(0.35)

    print("Operazione completata.")


if __name__ == "__main__":
    main()
