"""
FilmQID -> BoxOffice + Genres + Subjects (Wikidata)
Input: your existing long table with FilmQID (actor_filmography_long.xlsx)
Output:
  1) film_metadata.xlsx   (unique films + revenue/theme)
  2) actor_filmography_long_enriched.xlsx (optional merged version)

Requires: pip install pandas openpyxl requests
"""

import time
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------- CONFIG ----------
INPUT_LONG = r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\project\actor_filmography_long.xlsx"
OUTPUT_FILMS = r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\project\film_metadata.xlsx"
OUTPUT_LONG_ENRICHED = r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\project\actor_filmography_long_enriched.xlsx"

# How many FilmQIDs to query per request (keep moderate)
CHUNK_SIZE = 150

# Be polite to Wikidata
SLEEP_BETWEEN_CHUNKS = 0.3
# ---------------------------

SPARQL_URL = "https://query.wikidata.org/sparql"
HEADERS = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "qmul-filmography-project/1.0 (contact: student)"
}

session = requests.Session()
retry = Retry(
    total=6,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    raise_on_status=False
)
adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
session.mount("https://", adapter)
session.mount("http://", adapter)


def sparql(query: str) -> dict:
    r = session.get(
        SPARQL_URL,
        params={"query": query, "format": "json"},
        headers=HEADERS,
        timeout=(10, 120)
    )
    r.raise_for_status()
    return r.json()


def chunked(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def fetch_film_metadata(film_qids):
    """
    Returns rows: FilmQID, FilmLabel, Year, BoxOffice, Genres, Subjects
    BoxOffice = Wikidata P2142
    Genres    = P136
    Subjects  = P921 (main subject; closest to "theme")
    """
    values = " ".join(f"wd:{q}" for q in film_qids)

    query = f"""
    SELECT ?film ?filmLabel
            (SAMPLE(?year) AS ?yearSample)
            (GROUP_CONCAT(DISTINCT STR(?boxOffice); separator="|") AS ?boxOffices)
            (GROUP_CONCAT(DISTINCT STR(?budget); separator="|") AS ?budgets)
            (GROUP_CONCAT(DISTINCT ?genreLabel; separator="|") AS ?genres)
            (GROUP_CONCAT(DISTINCT ?subjectLabel; separator="|") AS ?subjects)
    WHERE {{
      VALUES ?film {{ {values} }}

      OPTIONAL {{
        ?film wdt:P577 ?date.
        BIND(YEAR(?date) AS ?year)
      }}

      OPTIONAL {{
        ?film wdt:P2142 ?boxStmt.
        ?boxStmt ps:P2142 ?boxOffice.
      }}
        OPTIONAL {{
        ?film wdt:P2130 ?budgetStmt.
        ?budgetStmt ps:P2130 ?budget.
        }}

      OPTIONAL {{ ?film wdt:P136 ?genre. }}
      OPTIONAL {{ ?film wdt:P921 ?subject. }}

      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    GROUP BY ?film ?filmLabel
    """

    data = sparql(query)
    rows = []
    for b in data.get("results", {}).get("bindings", []):
        film_uri = b["film"]["value"]
        film_qid = film_uri.rsplit("/", 1)[-1]

        film_label = b.get("filmLabel", {}).get("value")
        year = b.get("yearSample", {}).get("value")
        box_office = b.get("boxOfficeSample", {}).get("value")
        genres = b.get("genres", {}).get("value") or None
        subjects = b.get("subjects", {}).get("value") or None

        rows.append({
            "FilmQID": film_qid,
            "Film": film_label,
            "Year": int(year) if year else None,
            "BoxOffice": box_office,      # often missing on Wikidata
            "Genres": genres,
            "Subjects": subjects
        })
    return rows


def main():
    df_long = pd.read_excel(INPUT_LONG)

    if "FilmQID" not in df_long.columns:
        raise ValueError("Your input file must contain a 'FilmQID' column.")

    # unique QIDs, drop blanks
    qids = (
        df_long["FilmQID"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s.str.match(r"^Q\d+$")]
        .unique()
        .tolist()
    )

    print(f"Found {len(qids)} unique films with FilmQID.")

    all_rows = []
    for idx, qchunk in enumerate(chunked(qids, CHUNK_SIZE), start=1):
        print(f"Chunk {idx}: fetching {len(qchunk)} films...")
        all_rows.extend(fetch_film_metadata(qchunk))
        time.sleep(SLEEP_BETWEEN_CHUNKS)

    df_films = pd.DataFrame(all_rows).drop_duplicates(subset=["FilmQID"])
    df_films.to_excel(OUTPUT_FILMS, index=False)
    print(f"Saved film metadata to: {OUTPUT_FILMS}")

    # Optional: merge onto the long table
    df_long_enriched = df_long.merge(df_films, on="FilmQID", how="left", suffixes=("", "_from_wikidata"))
    df_long_enriched.to_excel(OUTPUT_LONG_ENRICHED, index=False)
    print(f"Saved enriched long table to: {OUTPUT_LONG_ENRICHED}")

    print("Done.")


if __name__ == "__main__":
    main()