import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Optional

import fitz
import requests


NOTION_VERSION = "2026-03-11"
MAX_SOURCE_CHARS = 120_000
DEFAULT_MAX_CHILD_PAGES = 5
SMALL_FILE_UPLOAD_LIMIT_BYTES = 20 * 1024 * 1024

CONCEPT_MAP_PROMPT = """Sei un analista concettuale esperto di coaching, didattica e organizzazione della conoscenza.
Riceverai:
- un documento sorgente lungo
- un focus
- elementi da ignorare
- temi che devono comparire nel risultato finale

Il tuo compito e' estrarre il succo della discussione senza impoverirla.

Regole:
1. Non inventare contenuti esterni alla fonte.
2. I temi must_cover devono essere tracciati esplicitamente.
3. Se un tema must_cover e' presente solo debolmente, segnalalo come debole invece di gonfiarlo.
4. La pagina madre dovra' rappresentare il filo della discussione.
5. Le sottopagine future dovranno contenere solo le "perle" riusabili che meritano autonomia.
6. Non creare sottopagine segnaposto.

Restituisci SOLO JSON valido, senza markdown esterno, senza commenti.
Schema obbligatorio:
{
  "document_title": "Titolo di lavoro del documento",
  "core_summary": "Sintesi sostanziale della discussione",
  "discussion_threads": [
    {
      "title": "Nome del thread",
      "summary": "Che cosa emerge davvero",
      "key_distinctions": ["distinzione 1", "distinzione 2"],
      "useful_examples": ["esempio o formulazione significativa"],
      "signals_of_value": ["perche' questo thread vale"]
    }
  ],
  "reusable_pearls": [
    {
      "title": "Titolo perla",
      "why_reusable": "Perche' questa idea merita autonomia",
      "content_focus": "Che cosa deve contenere la sottopagina",
      "source_threads": ["Thread di origine"]
    }
  ],
  "must_cover_status": [
    {
      "topic": "tema richiesto",
      "status": "covered|partial|weak",
      "notes": "come compare nel documento"
    }
  ]
}"""

STRUCTURE_PROMPT = """Sei un knowledge curator esperto di Notion.
Riceverai:
- un documento sorgente
- una concept map estratta dal documento
- istruzioni di focus/ignore/must_cover
- un limite massimo di sottopagine

Obiettivo:
1. costruire una pagina madre sostanziale che rappresenti bene la discussione;
2. creare sottopagine solo per le perle riusabili che meritano davvero autonomia;
3. evitare pagine vuote, segnaposto o troppo compresse.

Regole:
1. La pagina madre puo' essere lunga se serve.
2. Le sottopagine non sono obbligatorie in numero fisso.
3. Ogni sottopagina deve contenere contenuto gia' utile e riusabile, non un semplice titolo con due righe.
4. I temi must_cover devono comparire da qualche parte nel risultato finale, ma senza inventare contenuto.
5. Se un tema e' debole nella fonte, trattalo con cautela e senza forzature.
6. Non creare una sottopagina solo per "coprire una lista".

Restituisci SOLO JSON valido, senza markdown esterno, senza commenti.
Schema obbligatorio:
{
  "root_page": {
    "title": "Titolo pagina madre",
    "content_markdown": "Contenuto markdown sostanziale della pagina madre"
  },
  "child_pages": [
    {
      "title": "Titolo sottopagina",
      "content_markdown": "Contenuto markdown sostanziale della sottopagina",
      "why_created": "Perche' questa pagina merita autonomia"
    }
  ]
}"""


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
OPENAI_API_KEY = require_env("OPENAI_API_KEY")
NOTION_IMPORT_ROOT_PAGE_ID = require_env("NOTION_IMPORT_ROOT_PAGE_ID")

NOTION_HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Content-Type": "application/json",
    "Notion-Version": NOTION_VERSION,
}

OPENAI_HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "Content-Type": "application/json",
}


def notion_request(
    method: str,
    url: str,
    payload: Optional[dict] = None,
    params: Optional[dict] = None,
) -> dict:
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
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers=OPENAI_HEADERS,
        json={
            "model": OPENAI_MODEL,
            "temperature": temperature,
            "messages": messages,
        },
        timeout=120,
    )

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


def strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_json_response(raw_response: str, context_name: str) -> dict:
    cleaned = strip_code_fence(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"La risposta {context_name} non e' JSON valido:\n{raw_response}") from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(f"La risposta {context_name} deve essere un oggetto JSON.")

    return parsed


def extract_text_from_pdf(source_path: Path) -> str:
    document = fitz.open(source_path)
    pages_text = [page.get_text() for page in document]
    return "\n".join(pages_text).strip()


def extract_text_from_source(source_path: Path) -> str:
    suffix = source_path.suffix.lower()

    if suffix == ".pdf":
        text = extract_text_from_pdf(source_path)
    elif suffix in {".txt", ".md"}:
        text = source_path.read_text(encoding="utf-8")
    else:
        raise RuntimeError(f"Formato non supportato: {source_path.suffix}. Usa PDF, TXT o MD.")

    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        raise RuntimeError("Il documento sorgente e' vuoto o non contiene testo estraibile.")

    if len(normalized) > MAX_SOURCE_CHARS:
        print(
            f"Documento molto lungo: {len(normalized)} caratteri. "
            f"Verra' troncato a {MAX_SOURCE_CHARS} per questa V1."
        )
        normalized = normalized[:MAX_SOURCE_CHARS]

    return normalized


def validate_root_page_access() -> None:
    try:
        notion_request("GET", f"https://api.notion.com/v1/pages/{NOTION_IMPORT_ROOT_PAGE_ID}")
    except RuntimeError as exc:
        raise RuntimeError(
            "La pagina radice Notion non e' accessibile. "
            "Condividila con l'integration 'PNL Hub' e riprova."
        ) from exc


def load_job(job_path: Path) -> dict:
    if not job_path.exists():
        raise RuntimeError(f"File job non trovato: {job_path}")

    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Il file job non contiene JSON valido: {job_path}") from exc

    if not isinstance(job, dict):
        raise RuntimeError("Il job deve essere un oggetto JSON.")

    source = str(job.get("source", "")).strip()
    if not source:
        raise RuntimeError("Il job deve contenere il campo 'source'.")

    focus = job.get("focus", [])
    ignore = job.get("ignore", [])
    must_cover = job.get("must_cover", [])
    max_child_pages = job.get("max_child_pages", DEFAULT_MAX_CHILD_PAGES)

    if not isinstance(focus, list) or not all(isinstance(item, str) and item.strip() for item in focus):
        raise RuntimeError("Il campo 'focus' deve essere una lista di stringhe non vuote.")
    if not isinstance(ignore, list) or not all(isinstance(item, str) and item.strip() for item in ignore):
        raise RuntimeError("Il campo 'ignore' deve essere una lista di stringhe non vuote.")
    if not isinstance(must_cover, list) or not all(isinstance(item, str) and item.strip() for item in must_cover):
        raise RuntimeError("Il campo 'must_cover' deve essere una lista di stringhe non vuote.")
    if not isinstance(max_child_pages, int) or max_child_pages < 0 or max_child_pages > 10:
        raise RuntimeError("Il campo 'max_child_pages' deve essere un intero tra 0 e 10.")

    return {
        "source": source,
        "focus": focus,
        "ignore": ignore,
        "must_cover": must_cover,
        "max_child_pages": max_child_pages,
    }


def build_concept_map(source_text: str, job: dict, source_name: str) -> dict:
    user_prompt = (
        f"Nome sorgente: {source_name}\n\n"
        f"Focus prioritari:\n{json.dumps(job['focus'], ensure_ascii=False, indent=2)}\n\n"
        f"Temi da ignorare:\n{json.dumps(job['ignore'], ensure_ascii=False, indent=2)}\n\n"
        f"Temi che devono comparire da qualche parte nel risultato:\n{json.dumps(job['must_cover'], ensure_ascii=False, indent=2)}\n\n"
        "Documento sorgente:\n"
        f"{source_text}"
    )

    raw_response = openai_chat_completion(
        [
            {"role": "system", "content": CONCEPT_MAP_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    concept_map = parse_json_response(raw_response, "di concept map")

    if not concept_map.get("document_title") or not concept_map.get("core_summary"):
        raise RuntimeError("La concept map non contiene document_title o core_summary.")

    for key in ["discussion_threads", "reusable_pearls", "must_cover_status"]:
        if key not in concept_map or not isinstance(concept_map[key], list):
            raise RuntimeError(f"La concept map non contiene una lista valida per '{key}'.")

    return concept_map


def build_structure_plan(source_text: str, job: dict, source_name: str, concept_map: dict) -> dict:
    user_prompt = (
        f"Nome sorgente: {source_name}\n\n"
        f"Focus prioritari:\n{json.dumps(job['focus'], ensure_ascii=False, indent=2)}\n\n"
        f"Temi da ignorare:\n{json.dumps(job['ignore'], ensure_ascii=False, indent=2)}\n\n"
        f"Temi che devono comparire da qualche parte nel risultato:\n{json.dumps(job['must_cover'], ensure_ascii=False, indent=2)}\n\n"
        f"Numero massimo di sottopagine consentite: {job['max_child_pages']}\n\n"
        "Concept map:\n"
        f"{json.dumps(concept_map, ensure_ascii=False, indent=2)}\n\n"
        "Documento sorgente:\n"
        f"{source_text}"
    )

    raw_response = openai_chat_completion(
        [
            {"role": "system", "content": STRUCTURE_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    plan = parse_json_response(raw_response, "di struttura finale")

    root_page = plan.get("root_page", {})
    child_pages = plan.get("child_pages", [])

    if not isinstance(root_page, dict) or not isinstance(child_pages, list):
        raise RuntimeError("Il piano restituito non rispetta lo schema atteso.")
    if not root_page.get("title") or not root_page.get("content_markdown"):
        raise RuntimeError("Il piano non contiene una pagina madre valida.")

    if len(child_pages) > job["max_child_pages"]:
        child_pages = child_pages[:job["max_child_pages"]]
        plan["child_pages"] = child_pages

    return plan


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


def create_notion_page(parent_page_id: str, title: str, markdown_content: str) -> dict:
    blocks = markdown_to_notion_blocks(markdown_content)
    payload = {
        "parent": {"type": "page_id", "page_id": parent_page_id},
        "properties": {
            "title": {
                "title": [
                    {
                        "type": "text",
                        "text": {"content": title[:2000]},
                    }
                ]
            }
        },
        "children": blocks[:100],
    }

    page = notion_request("POST", "https://api.notion.com/v1/pages", payload=payload)
    if len(blocks) > 100:
        append_blocks_to_page(page["id"], blocks[100:])

    return page


def append_blocks_to_page(page_id: str, blocks: List[dict]) -> None:
    url = f"https://api.notion.com/v1/blocks/{page_id}/children"
    for start in range(0, len(blocks), 100):
        chunk = blocks[start:start + 100]
        notion_request("PATCH", url, payload={"children": chunk})


def create_file_upload() -> dict:
    return notion_request("POST", "https://api.notion.com/v1/file_uploads", payload={})


def send_file_upload(file_upload_id: str, source_path: Path) -> dict:
    url = f"https://api.notion.com/v1/file_uploads/{file_upload_id}/send"
    with source_path.open("rb") as file_handle:
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {NOTION_TOKEN}",
                "Notion-Version": NOTION_VERSION,
            },
            files={"file": (source_path.name, file_handle)},
            timeout=120,
        )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Errore Notion API file upload ({response.status_code}): {response.text}") from exc

    return response.json()


def append_source_file_block(page_id: str, source_path: Path) -> None:
    if source_path.stat().st_size > SMALL_FILE_UPLOAD_LIMIT_BYTES:
        print(
            f"Fonte originale non allegata: {source_path.name} supera il limite di "
            f"{SMALL_FILE_UPLOAD_LIMIT_BYTES // (1024 * 1024)} MB per il direct upload."
        )
        return

    print(f"Upload della fonte originale in Notion: {source_path.name}")
    file_upload = create_file_upload()
    uploaded = send_file_upload(file_upload["id"], source_path)
    if uploaded.get("status") != "uploaded":
        raise RuntimeError(f"Upload della fonte non completato correttamente: {uploaded}")

    source_block_type = "pdf" if source_path.suffix.lower() == ".pdf" else "file"
    block_payload = {
        "children": [
            heading_block(2, "Fonte originale"),
            paragraph_block(f"File allegato automaticamente: {source_path.name}"),
            {
                "object": "block",
                "type": source_block_type,
                source_block_type: {
                    "type": "file_upload",
                    "file_upload": {"id": file_upload["id"]},
                    "caption": [],
                },
            },
        ]
    }
    notion_request(
        "PATCH",
        f"https://api.notion.com/v1/blocks/{page_id}/children",
        payload=block_payload,
    )


def create_structure_in_notion(plan: dict, concept_map: dict, source_name: str, source_path: Path, job: dict) -> str:
    metadata_lines = [f"- Sorgente: {source_name}"]
    if job["focus"]:
        metadata_lines.append(f"- Focus: {'; '.join(job['focus'])}")
    if job["ignore"]:
        metadata_lines.append(f"- Ignore: {'; '.join(job['ignore'])}")
    if job["must_cover"]:
        metadata_lines.append(f"- Must cover: {'; '.join(job['must_cover'])}")

    must_cover_lines = []
    for item in concept_map.get("must_cover_status", []):
        topic = str(item.get("topic", "")).strip()
        status = str(item.get("status", "")).strip()
        notes = str(item.get("notes", "")).strip()
        if topic:
            must_cover_lines.append(f"- {topic} -> {status}: {notes}")

    root_markdown = (
        f"{plan['root_page']['content_markdown']}\n\n"
        "## Metadata\n"
        + "\n".join(metadata_lines)
    )
    if must_cover_lines:
        root_markdown += "\n\n## Must Cover Status\n" + "\n".join(must_cover_lines)

    root_page = create_notion_page(
        NOTION_IMPORT_ROOT_PAGE_ID,
        plan["root_page"]["title"],
        root_markdown,
    )

    append_source_file_block(root_page["id"], source_path)

    for child in plan.get("child_pages", []):
        title = str(child.get("title", "")).strip()
        content_markdown = str(child.get("content_markdown", "")).strip()
        why_created = str(child.get("why_created", "")).strip()
        if not title or not content_markdown:
            continue

        if why_created:
            content_markdown = f"{content_markdown}\n\n## Perche' esiste questa pagina\n{why_created}"

        create_notion_page(root_page["id"], title, content_markdown)

    return root_page["url"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Traduce un documento sorgente in una pagina madre Notion + perle riusabili."
    )
    parser.add_argument("job", help="File JSON con source, focus, ignore e must_cover.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stampa concept map e piano finale senza scrivere in Notion.",
    )
    args = parser.parse_args()

    job_path = Path(args.job)
    if not job_path.is_absolute():
        job_path = Path.cwd() / job_path

    job = load_job(job_path)

    source_path = Path(job["source"])
    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path
    if not source_path.exists():
        raise RuntimeError(f"File sorgente non trovato: {source_path}")

    source_text = extract_text_from_source(source_path)
    print(f"Testo estratto da {source_path.name}: {len(source_text)} caratteri.")

    concept_map = build_concept_map(source_text, job, source_path.name)
    plan = build_structure_plan(source_text, job, source_path.name, concept_map)

    if args.dry_run:
        print("=== CONCEPT MAP ===")
        print(json.dumps(concept_map, ensure_ascii=False, indent=2))
        print("\n=== FINAL PLAN ===")
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    validate_root_page_access()
    page_url = create_structure_in_notion(plan, concept_map, source_path.name, source_path, job)
    print(f"Struttura creata con successo: {page_url}")


if __name__ == "__main__":
    main()
