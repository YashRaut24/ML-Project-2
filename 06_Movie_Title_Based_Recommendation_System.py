import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("movies.csv")

def clean_function(text):
    text = text.lower()
    text = text.replace("(", "").replace(")", "")
    text = re.sub(r'\d+', '', text)
    return text.strip()

cv1 = CountVectorizer()

data["clean_title"] = data["title"].apply(clean_function)
vector_title = cv1.fit_transform(data["clean_title"])

print(data["title"])
print(data["clean_title"])

user_title = input("Enter title: ")
clean_user_title = clean_function(user_title)
vector_user_title = cv1.transform([clean_user_title])

cs1 = cosine_similarity(vector_user_title,vector_title)
cs1 = cs1.flatten()

movie_index = cs1.argmax()
chosen_movie = data.iloc[movie_index]
print(chosen_movie)

genre_user = chosen_movie["genres"]
print(genre_user)

cv2 = CountVectorizer()
data["clean_genres"] = data["genres"].str.replace("|"," ").str.lower()
vector_genres = cv2.fit_transform(data["clean_genres"])

clean_genres_user = genre_user.replace("|"," ").lower()
print(clean_genres_user)

vector_genres_user = cv2.transform([clean_genres_user])

cs2 = cosine_similarity(vector_genres_user,vector_genres)
cs2 = cs2.flatten()

sorted_score = cs2.argsort()[::-1]
recommended_movies = sorted_score[1:11]

movies = data.iloc[recommended_movies]
print(movies["title"])
