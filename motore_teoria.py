import argparse
import importlib.util
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests


NOTION_VERSION = "2022-06-28"
TITLE_PROPERTY = "Nome del Concetto"
RICH_TEXT_PROPERTIES = {
    "Messaggio Chiave": "messaggio_chiave",
    "Temi Collegati": "temi_collegati",
    "Errori Tipici": "errori_tipici",
    "Concetti Correlati": "concetti_correlati",
}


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
NOTION_TOKEN = require_env("NOTION_TOKEN")
TEORIA_DB_ID = require_env("TEORIA_DB_ID")

HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Content-Type": "application/json",
    "Notion-Version": NOTION_VERSION,
}


def notion_request(method: str, url: str, payload: Optional[dict] = None) -> dict:
    response = requests.request(method, url, headers=HEADERS, json=payload, timeout=60)

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore Notion API ({response.status_code}): {response.text}") from exc

    return response.json()


def load_concepts_from_file(source: str) -> List[dict]:
    source_path = Path(source)
    if source_path.suffix != ".py":
        source_path = source_path.with_suffix(".py")

    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path

    if not source_path.exists():
        raise FileNotFoundError(f"File dati non trovato: {source_path}")

    module_name = source_path.stem
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossibile caricare il modulo: {source_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    concetti = getattr(module, "concetti_pnl", None)
    if not isinstance(concetti, list):
        raise RuntimeError(f"{source_path.name} non espone una lista 'concetti_pnl'.")

    return concetti


def chunk_text(text: str, chunk_size: int = 1900) -> List[str]:
    if not text:
        return []
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def to_rich_text(text: str) -> List[dict]:
    return [{"type": "text", "text": {"content": chunk}} for chunk in chunk_text(text)]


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


def extract_title_plain_text(page: dict, property_name: str) -> Optional[str]:
    title_array = page.get("properties", {}).get(property_name, {}).get("title", [])
    if not title_array:
        return None

    text = "".join(item.get("plain_text", "") for item in title_array).strip()
    return text or None


def validate_database_schema() -> None:
    url = f"https://api.notion.com/v1/databases/{TEORIA_DB_ID}"
    database = notion_request("GET", url)
    properties = database.get("properties", {})

    expected = {
        TITLE_PROPERTY: "title",
        "Messaggio Chiave": "rich_text",
        "Temi Collegati": "rich_text",
        "Errori Tipici": "rich_text",
        "Concetti Correlati": "rich_text",
    }

    missing = [name for name in expected if name not in properties]
    if missing:
        raise RuntimeError(
            "Nel database 'Concetti Teorici' mancano queste proprieta': "
            + ", ".join(missing)
        )

    wrong_type = []
    for name, expected_type in expected.items():
        actual_type = properties[name].get("type")
        if actual_type != expected_type:
            wrong_type.append(f"{name}={actual_type} (atteso {expected_type})")

    if wrong_type:
        raise RuntimeError("Schema Notion non valido: " + "; ".join(wrong_type))


def get_existing_concepts() -> Dict[str, str]:
    print("Lettura dei concetti teorici gia' presenti nel database...")
    existing: Dict[str, str] = {}

    for page in query_all_pages(TEORIA_DB_ID):
        title = extract_title_plain_text(page, TITLE_PROPERTY)
        if title:
            existing[title] = page["id"]

    print(f"Trovati {len(existing)} concetti gia' presenti.")
    return existing


def build_properties_payload(concetto: dict) -> dict:
    properties = {
        TITLE_PROPERTY: {
            "title": [
                {
                    "type": "text",
                    "text": {"content": concetto["nome"][:2000]},
                }
            ]
        }
    }

    for notion_property, source_key in RICH_TEXT_PROPERTIES.items():
        value = str(concetto.get(source_key, "") or "")
        properties[notion_property] = {"rich_text": to_rich_text(value)}

    return properties


def upsert_concept(concetto: dict, existing_concepts: Dict[str, str]) -> tuple[str, str]:
    properties = build_properties_payload(concetto)
    existing_page_id = existing_concepts.get(concetto["nome"])

    if existing_page_id:
        url = f"https://api.notion.com/v1/pages/{existing_page_id}"
        notion_request("PATCH", url, {"properties": properties})
        return "updated", existing_page_id

    url = "https://api.notion.com/v1/pages"
    page = notion_request(
        "POST",
        url,
        {
            "parent": {"database_id": TEORIA_DB_ID},
            "properties": properties,
        },
    )
    return "created", page["id"]


def validate_input_data(concetti: List[dict]) -> None:
    required_keys = {"nome", "messaggio_chiave", "temi_collegati", "errori_tipici", "concetti_correlati"}

    for index, concetto in enumerate(concetti, start=1):
        if not isinstance(concetto, dict):
            raise RuntimeError(f"Elemento #{index} non valido: atteso dict, trovato {type(concetto).__name__}.")

        missing = sorted(required_keys - set(concetto.keys()))
        if missing:
            raise RuntimeError(f"Elemento #{index} incompleto: mancano {', '.join(missing)}.")

        if not str(concetto.get("nome", "")).strip():
            raise RuntimeError(f"Elemento #{index} non valido: 'nome' e' vuoto.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Importa o aggiorna concetti teorici PNL in un database Notion."
    )
    parser.add_argument(
        "source",
        help="File Python sorgente con la lista concetti_pnl, ad esempio dati_teoria_1.py",
    )
    args = parser.parse_args()

    validate_database_schema()
    concetti = load_concepts_from_file(args.source)
    validate_input_data(concetti)
    existing_concepts = get_existing_concepts()

    print(f"Import di {len(concetti)} concetti da {args.source}...")
    created = 0
    updated = 0

    for index, concetto in enumerate(concetti, start=1):
        action, page_id = upsert_concept(concetto, existing_concepts)
        if action == "created":
            created += 1
            print(f"[{index}/{len(concetti)}] Creato: {concetto['nome']}")
        else:
            updated += 1
            print(f"[{index}/{len(concetti)}] Aggiornato: {concetto['nome']}")

        existing_concepts[concetto["nome"]] = page_id
        time.sleep(0.5)

    print(f"Operazione completata. Creati: {created}. Aggiornati: {updated}.")


if __name__ == "__main__":
    main()
