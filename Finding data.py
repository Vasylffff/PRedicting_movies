
API_KEY = "AIzaSyDmsEjDFAAq3lW2UkOiy5fslaEyEIjeD3I"

import requests
import pandas as pd
import time



def get_trailer_stats(movie_title, api_key):
    query = f"{movie_title} official trailer"

    # Search
    search_url = "https://www.googleapis.com/youtube/v3/search"
    search_params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "maxResults": 1,
        "key": api_key
    }
    search_resp = requests.get(search_url, params=search_params).json()

    if not search_resp.get("items"):
        return None

    video_id = search_resp["items"][0]["id"]["videoId"]

    # Video statistics
    video_url = "https://www.googleapis.com/youtube/v3/videos"
    video_params = {
        "part": "statistics",
        "id": video_id,
        "key": api_key
    }
    video_resp = requests.get(video_url, params=video_params).json()

    if not video_resp.get("items"):
        return None

    stats = video_resp["items"][0].get("statistics", {})

    return {
        "TrailerViews": int(stats.get("viewCount", 0)),
        "TrailerLikes": int(stats["likeCount"]) if "likeCount" in stats else None,
        "TrailerComments": int(stats.get("commentCount", 0)),
    }

# Load your movies
data = pd.read_excel(r"C:\Users\Basyl\Downloads\large_movies_dataset_done (1).xlsx")
titles = data["Title"].head(10).tolist()

rows = []
request_count = 0
for t in titles:
    s = get_trailer_stats(t, API_KEY)
    if s is None:
        rows.append({"Title": t, "video_id": None, "TrailerViews": None, "TrailerLikes": None, "TrailerComments": None})
    else:
        rows.append({"Title": t, **s})
    request_count += 1
    if request_count % 5 == 0:
        print(f"Sleeping for 10 seconds to avoid spikes[{request_count}]...")
        

trailer_df = pd.DataFrame(rows)


# Save
print(trailer_df)

#trailer_df.to_excel(r"C:\Users\Basyl\Downloads\trailer_stats.xlsx", index=False)