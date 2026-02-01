



import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import statsmodels.api as sm

path = r"C:\Users\Basyl\.cache\kagglehub\datasets\juzershakir\tmdb-movies-dataset\versions\1"



# USE CACHED PATH (no Kaggle API call)
path = r"C:\Users\andre\OneDrive\Documentos\GitHub\IA-ML-DL-DataScience-Notebooks-and-Projects\Datasets\Movies Dataset"

data = pd.read_csv(r"C:\Users\Basyl\OneDrive - Queen Mary, University of London\Desktop\TMDB  IMDB Movies Dataset.csv")

# Select features and target
features = [   "release_date",  "runtime", "adult",  "budget",  "genres",  "spoken_languages", ]
data = data[features + ["revenue"]]
# Drop missing / zero values
data = data.copy()
data = data.dropna()
dt = pd.to_datetime(data["release_date"], errors="coerce")
data["release_year"] = dt.dt.year
data["release_month"] = dt.dt.month
data["release_weekday"] = dt.dt.weekday


data = data.drop(columns=["release_date"])

from sklearn.preprocessing import MultiLabelBinarizer

data["genres_list"] = data["genres"].fillna("").apply(
    lambda s: sorted(set(g.strip() for g in s.split(",") if g.strip()))
)
data["spoken_languages_list"] = data["spoken_languages"].fillna("").apply(
    lambda s: sorted(set(l.strip() for l in s.split(",") if l.strip()))
)



mlb = MultiLabelBinarizer()
genres_encoded = mlb.fit_transform(data["genres_list"])

genres_df = pd.DataFrame(
    genres_encoded,
    columns=[f"genre_{g}" for g in mlb.classes_],
    index=data.index
)

data = pd.concat([data, genres_df], axis=1)


top_langs = (
    data["spoken_languages_list"]
    .explode()
    .value_counts()
    .head(5)
    .index
)

for lang in top_langs:
    data[f"lang_{lang}"] = data["spoken_languages_list"].apply(
        lambda x: int(lang in x) if isinstance(x, list) else 0
    )
    



data = data.drop(columns=["spoken_languages", "spoken_languages_list"])
data = data.drop(columns=["genres", "genres_list"])
data = data[data["budget"] > 0]
data = data[data["revenue"] > 0]
data["adult"] = data["adult"].astype(int)



features.remove("release_date")
features.remove("genres")
features.remove("spoken_languages")
features.append("runtime")
features.remove("adult")
genre_cols = [c for c in data.columns if c.startswith("genre_")]
genre_cols.remove("genre_TV Movie")
genre_cols.remove("genre_Science Fiction")
genre_cols.remove("genre_Romance")
genre_cols.remove("genre_Music")
genre_cols.remove("genre_Mystery")
genre_cols.remove("genre_Documentary")
genre_cols.remove("genre_Comedy")
genre_cols.remove("genre_War")
genre_cols.remove("genre_Fantasy")  

#Cycle encoding

#


X = data[features + ["release_weekday", "release_month", "release_year"] + genre_cols ].copy()
print(X.dtypes[X.dtypes == "object"])
y = data["revenue"].copy()
corr = data.corr()["revenue"].sort_values(ascending=False)
print(corr)
corr_spearman = data[features + ["revenue"]].corr(method="spearman")["revenue"]
print(corr_spearman, " something")
plt.bar(corr.index, corr.values)
plt.xticks(rotation=45)
plt.show()
"""for feature in data:
    plt.figure()

    plt.scatter(data[feature], data["revenue"], )
    plt.xlabel(feature)
    plt.ylabel("revenue")
    plt.show()"""



# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

print("R² score:", model.score(X_test, y_test))


X_sm = sm.add_constant(X)
X_sm = X_sm.apply(pd.to_numeric, errors="coerce")
X_sm = X_sm.dropna()
y_sm = y.loc[X_sm.index]
model_sm = sm.OLS(y_sm, X_sm).fit()
print(model_sm.summary())

