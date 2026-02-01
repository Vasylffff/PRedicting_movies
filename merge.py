import pandas as pd

movies1 = pd.read_csv(r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\Desktop\TMDB  IMDB Movies Dataset.csv")
movies2 = pd.read_excel(r"C:\Users\Basyl\Downloads\large_movies_dataset_done (1).xlsx")
moviess3 = pd.read_csv(r"C:\Users\Basyl\Downloads\movie_tmdb_dataset.csv")
print("moviess3 columns:", moviess3.columns.tolist())

# 1) Make years
movies1["release_year"] = pd.to_datetime(movies1["release_date"], errors="coerce").dt.year
moviess3["release_year"] = pd.to_datetime(moviess3["release_date"], errors="coerce").dt.year
movies2["ReleaseYear"] = pd.to_numeric(movies2["ReleaseYear"], errors="coerce")

# 2) Clean titles
def clean_title(s):
    return (
        s.astype(str).str.lower().str.strip()
         .str.replace(r"[^a-z0-9 ]", "", regex=True)
         .str.replace(r"\s+", " ", regex=True)
    )

movies2["title_clean"]  = clean_title(movies2["Title"])
movies1["title_clean"]  = clean_title(movies1["title"])
moviess3["title_clean"] = clean_title(moviess3["title"])

# 3) Deduplicate right tables (prevents many-to-many merges)
movies1_u = movies1.sort_values("numVotes", ascending=False).drop_duplicates(
    subset=["title_clean", "release_year"], keep="first"
)
moviess3_u = moviess3.sort_values("directors", ascending=False).drop_duplicates(
    subset=["title_clean", "release_year"], keep="first"
)

# 4) Merge ONCE (use the deduped tables)
merged = movies2.merge(
    movies1_u,
    left_on=["title_clean", "ReleaseYear"],
    right_on=["title_clean", "release_year"],
    how="left",
    suffixes=("", "_m1")
)

merged = merged.merge(
    moviess3_u,
    left_on=["title_clean", "ReleaseYear"],
    right_on=["title_clean", "release_year"],
    how="left",
    suffixes=("", "_m3")
)
print([c for c in merged.columns if c.endswith("_m3")][:50])


def fill_missing_or_zero(main, backup):
    if main not in merged.columns or backup not in merged.columns:
        return
    merged[main] = merged[main].mask(merged[main].isna() | (merged[main] == 0), merged[backup])


fill_missing_or_zero("budget", "budget_m3")
fill_missing_or_zero("revenue", "revenue_m3")

cast_cols = [c for c in merged.columns if "cast" in c.lower()]
print(cast_cols)

fill_pairs = {
    "budget": "budget_m3",
    "revenue": "revenue_m3",
    "runtime": "runtime_minutes",
    "release_date": "release_date",
    "genres": "genres",
    "production_companies": "production_companies",
    "cast": "cast_top_10",
    "directors": "directors_m3",
    "writers": "writers",
}

for main, backup in fill_pairs.items():
    if main in merged.columns and backup in merged.columns:
        merged[main] = merged[main].combine_first(merged[backup])
# Drop backup columns
cols_to_drop = [c for c in merged.columns if c.endswith("_m3")]
merged = merged.drop(columns=cols_to_drop)

# 5) Quick merge quality checks
print("rows movies2:", len(movies2))
print("rows merged:", len(merged))
print("match rate movies1 (tconst):", merged["tconst"].notna().mean() if "tconst" in merged.columns else "no tconst")
print("match rate moviess3 (imdb_id):", merged["imdb_id"].notna().mean() if "imdb_id" in merged.columns else "no imdb_id")

# 6) Keep only rows with box office (training set)
cleaned = merged.dropna(subset=["WorldwideBoxOffice"])

# 7) Save CLEANED (not merged)
cleaned.to_csv(
    r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\project\merged_movies2.csv",
    index=False
)

print("Saved:", r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\project\merged_movies2.csv")