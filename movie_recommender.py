import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load Dataset
df = pd.read_csv("TeluguMovies_dataset.csv")

# 2. Display first rows
print(df.head())

# 3. Handle missing values
df['Genre'] = df['Genre'].fillna('')
df['Overview'] = df['Overview'].fillna('')

# 4. Combine features
df['combined'] = df['Genre'] + " " + df['Overview']

# 5. Convert text to vectors (TF-IDF)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])

# 6. Compute similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 7. Reset index for easy lookup
df = df.reset_index()

# 8. Recommendation Function
def recommend(movie_name, top_n=5):
    movie_name = movie_name.lower()

    # Find movie index
    indices = df[df['Movie'].str.lower() == movie_name].index

    if len(indices) == 0:
        return ["Movie not found in dataset"]

    idx = indices[0]

    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort movies based on similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get top N similar movies (skip itself)
    sim_scores = sim_scores[1:top_n+1]

    movie_indices = [i[0] for i in sim_scores]

    return df['Movie'].iloc[movie_indices].tolist()

# 9. Test the system
if __name__ == "__main__":
    movie = input("Enter movie name: ")
    results = recommend(movie)

    print("\nRecommended Movies:")
    for m in results:
        print(m)