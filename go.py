import requests
import time
import os
from pathlib import Path
from dati_pnl import concetti_pnl  # ECCO LA MAGIA: importiamo i dati dall'altro file!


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
# INSERISCI QUI I TUOI DATI NOTION
# ==========================================
NOTION_TOKEN = require_env("NOTION_TOKEN")
PAGE_ID = require_env("CONCEPTS_DB_PARENT_PAGE_ID")

HEADERS = {
    "Authorization": f"Bearer {NOTION_TOKEN}",
    "Content-Type": "application/json",
    "Notion-Version": "2022-06-28"
}

def create_database():
    print("Creazione del Database 'Knowledge Graph PNL' in corso...")
    url = "https://api.notion.com/v1/databases"
    
    payload = {
        "parent": {"type": "page_id", "page_id": PAGE_ID},
        "title": [{"type": "text", "text": {"content": "Motore PNL: Concetti Canonici (Completo)"}}],
        "icon": {"type": "emoji", "emoji": "🧠"},
        "properties": {
            "Nome": {"title": {}},
            "Tipo": {
                "select": {
                    "options": [
                        {"name": "Principio", "color": "blue"},
                        {"name": "Modello", "color": "purple"},
                        {"name": "Tecnica", "color": "green"}
                    ]
                }
            },
            "Messaggio Chiave Docente": {"rich_text": {}},
            "Errori Tipici": {"rich_text": {}},
            "Concetti Correlati": {"multi_select": {}}
        }
    }
    
    response = requests.post(url, headers=HEADERS, json=payload)
    if response.status_code == 200:
        db_id = response.json()["id"]
        print(f"Database creato con successo! ID: {db_id}")
        return db_id
    else:
        print(f"Errore nella creazione del DB: {response.text}")
        return None

def add_concept_to_db(db_id, concetto):
    url = "https://api.notion.com/v1/pages"
    
    tags_correlati = [{"name": tag} for tag in concetto["correlati"]]
    
    payload = {
        "parent": {"database_id": db_id},
        "properties": {
            "Nome": {"title": [{"text": {"content": concetto["nome"]}}]},
            "Tipo": {"select": {"name": concetto["tipo"]}},
            "Messaggio Chiave Docente": {"rich_text": [{"text": {"content": concetto["messaggio"]}}]},
            "Errori Tipici": {"rich_text": [{"text": {"content": concetto["errori"]}}]},
            "Concetti Correlati": {"multi_select": tags_correlati}
        }
    }
    
    response = requests.post(url, headers=HEADERS, json=payload)
    if response.status_code == 200:
        print(f"✔️ Inserito: {concetto['nome']}")
    else:
        print(f"❌ Errore inserimento {concetto['nome']}: {response.text}")

def main():
    db_id = create_database()
    if db_id:
        print(f"\nInizio popolamento massivo dei {len(concetti_pnl)} concetti canonici...")
        for i, concetto in enumerate(concetti_pnl):
            print(f"Sto elaborando {i+1}/{len(concetti_pnl)}...")
            add_concept_to_db(db_id, concetto)
            time.sleep(0.4) # Leggera pausa per evitare blocchi da parte di Notion
        print("\n🚀 Operazione completata! Il tuo Knowledge Graph PNL è pronto su Notion.")

if __name__ == "__main__":
    main()
