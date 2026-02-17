"""
Clean movie dataset for regression analysis
Removes columns that are not useful for modeling (paths, IDs, duplicates, etc.)
"""

import pandas as pd
from pathlib import Path
import argparse

def clean_dataset_for_regression(df):
    """
    Remove columns that cannot be used in regression models
    Returns cleaned dataframe and list of removed columns
    """
    
    # Define patterns for columns to remove
    # Keep only top N actor slots (default 5); drop the rest
    MAX_ACTORS = 5

    remove_patterns = [
        # IDs and identifiers
        'id', '_id', 'tconst', 'index', 'unnamed',
        # Dates (drop year columns too per requirement)
        'releasedate', 'date', 'premier', 'releaseyear', 'release_year',
        # Text descriptions
        'title', 'name', 'overview', 'description', 'synopsis', 'plot', 'tagline',
        # URLs and paths
        'path', 'filepath', 'url', 'link', 'href', 'poster', 'image',
        # Social media
        'facebook', 'twitter', 'instagram', 'website', 'homepage',
        # Raw lists and text fields that need separate processing
        'cast', 'genre', 'keyword', 
        'production_compan', 'production_countr', 'spoken_language',
        # Status and metadata
        'status', 'adult', 'original_title', 'original_language',
        # Ratings and popularity (drop all rating-related columns)
        'vote_average', 'vote_count', 'averagerating', 'numvotes', 'tmdb_rating', 'popularity',
        # Drop raw ProductionBudget (keep numeric cleaned version)
        'productionbudget',
        # Non-adjusted financial columns (keep only adjusted versions)
        'productionbudget_old', 'domesticboxoffice',
        'internationalboxoffice', 'openingweekend',
        # Duplicate or calculated fields
        '__prod_num', '__tmdb_num', 'title_clean', 'release_year',
        # Trend data that's pre-release specific
        'trend_pre_release', 'trend_term_used', 'trend_geo_used',
        # Drop revenue fields to avoid duplication with WorldwideBoxOffice
        # (handled explicitly below to avoid removing actor revenue columns)
        # Individual actor columns above MAX_ACTORS
        'actor_6_', 'actor_7_', 'actor_8_', 'actor_9_', 'actor_10_',
        # Remove actor text names (keep only metrics)
        'top_10_actors', 'cast_top_10',
    ]
    
    # Columns to definitely keep (case-insensitive patterns)
    keep_patterns = [
        'adjusted_2024',  # Our inflation-adjusted columns (most important!)
        'worldwideboxoffice',  # Keep target
        'runtime',  # Movie length
        'theater', 'theatre', 'screen',  # Theater counts
        'top10_movie_count_sum',  # Aggregate actor metrics
        'director',  # Keep directors for analysis
        'writer',  # Keep writers for analysis
        'productionbudget_num',  # Keep numeric budget
        'genre_',  # Keep genre indicators
        'country_top20_',  # Keep country indicators
    ]
    
    columns_to_drop = []
    
    for col in df.columns:
        col_lower = col.lower()
        
        # First check if it should be kept
        should_keep = any(pattern in col_lower for pattern in keep_patterns)
        if should_keep:
            continue
        
        # Then check if it should be removed
        should_remove = any(pattern in col_lower for pattern in remove_patterns)
        if should_remove:
            columns_to_drop.append(col)
            continue
    
    # Shift actors if they have zero revenue: 2->1, 3->2, 4->3, etc.
    print("\nShifting actor columns where revenue is zero...")
    for target_pos in range(1, MAX_ACTORS + 1):  # positions 1..MAX_ACTORS
        total_revenue_col = f'actor_{target_pos}_total_revenue'
        avg_revenue_col = f'actor_{target_pos}_avg_revenue'
        movie_count_col = f'actor_{target_pos}_movie_count'
        
        if total_revenue_col in df.columns:
            # Check if this position has all zeros
            if (df[total_revenue_col].fillna(0) == 0).all():
                print(f"  Actor {target_pos} has zero revenue, looking for replacement...")
                
                # Try to find a replacement from positions target_pos+1 through MAX_ACTORS
                for source_pos in range(target_pos + 1, MAX_ACTORS + 1):
                    source_total_col = f'actor_{source_pos}_total_revenue'
                    source_avg_col = f'actor_{source_pos}_avg_revenue'
                    source_count_col = f'actor_{source_pos}_movie_count'
                    
                    if source_total_col in df.columns:
                        # Check if source has non-zero revenue
                        if not (df[source_total_col].fillna(0) == 0).all():
                            print(f"    Replacing actor {target_pos} with actor {source_pos}")
                            # Copy source to target
                            df[total_revenue_col] = df[source_total_col]
                            df[avg_revenue_col] = df[source_avg_col]
                            df[movie_count_col] = df[source_count_col]
                            break
                else:
                    print(f"    No replacement found for actor {target_pos} (all subsequent actors have zero revenue)")
    
    # Now remove any remaining zero-revenue actors in positions 1..MAX_ACTORS
    for i in range(1, MAX_ACTORS + 1):
        total_revenue_col = f'actor_{i}_total_revenue'
        avg_revenue_col = f'actor_{i}_avg_revenue'
        movie_count_col = f'actor_{i}_movie_count'
        
        if total_revenue_col in df.columns:
            # If still all zeros after shifting, remove these columns
            if (df[total_revenue_col].fillna(0) == 0).all():
                print(f"  Removing actor {i} columns (still zero after shifting)")
                columns_to_drop.extend([total_revenue_col, avg_revenue_col, movie_count_col])
    
    # Explicitly drop base revenue columns (but keep actor revenue metrics)
    for col in ["revenue", "revenue_num"]:
        if col in df.columns:
            columns_to_drop.append(col)

    # Drop actor name columns above MAX_ACTORS (actor_6 .. actor_10)
    for i in range(MAX_ACTORS + 1, 11):
        columns_to_drop.append(f"actor_{i}")

    # Remove duplicates from drop list
    columns_to_drop = list(set(columns_to_drop))
    
    return df.drop(columns=columns_to_drop, errors='ignore'), columns_to_drop


# Main execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean movie dataset for regression analysis.")
    parser.add_argument("--input", help="Input CSV path")
    parser.add_argument("--output", help="Output CSV path")
    args = parser.parse_args()

    # Prefer non-inflation final table when present, then fall back
    INPUT_FILES = [
        "final_version_table.csv",
        "final_version_table_inflation_adjusted.csv",
        "merged_movies5_inflation_adjusted.csv",
        "merged_movies5.csv",
    ]

    if args.input:
        input_file = args.input
    else:
        input_file = None
        for f in INPUT_FILES:
            if Path(f).exists():
                input_file = f
                break

        if not input_file:
            raise FileNotFoundError(f"No input file found. Expected one of: {INPUT_FILES}")
    
    print("="*60)
    print("DATA CLEANING FOR REGRESSION ANALYSIS")
    print("="*60)
    print(f"\nLoading: {input_file}")
    
    df = pd.read_csv(input_file)
    print(f"Rows: {len(df):,}")
    print(f"Columns before cleaning: {len(df.columns)}")
    
    # Clean the dataset
    df_cleaned, dropped_cols = clean_dataset_for_regression(df)
    
    print(f"\n" + "="*60)
    print("CLEANING RESULTS")
    print("="*60)
    print(f"Columns after cleaning: {len(df_cleaned.columns)}")
    print(f"Columns removed: {len(dropped_cols)}")
    
    if dropped_cols:
        print(f"\nRemoved columns:")
        for col in sorted(dropped_cols):
            print(f"  - {col}")
    
    print(f"\nRemaining columns:")
    for col in sorted(df_cleaned.columns):
        non_null = df_cleaned[col].notna().sum()
        pct = (non_null / len(df_cleaned)) * 100
        dtype = df_cleaned[col].dtype
        print(f"  - {col:45s} ({non_null:,} values, {pct:.1f}%, {dtype})")
    
    # Save cleaned dataset
    output_file = args.output or input_file.replace('.csv', '_cleaned.csv')
    if '_cleaned_cleaned' in output_file:
        output_file = output_file.replace('_cleaned_cleaned', '_cleaned')
    
    df_cleaned.to_csv(output_file, index=False)
    
    print(f"\n" + "="*60)
    print(f"Saved cleaned dataset: {output_file}")
    print(f"Total rows: {len(df_cleaned):,}")
    print(f"Total columns: {len(df_cleaned.columns)}")
    print(f"Columns for regression: {list(df_cleaned.columns)}")
    print("="*60)
