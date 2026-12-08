import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

name = input("Enter file name: ")
f = open(name,"r")
s1 = f.read()
print(s1)
f.close()

name = input("Enter file name: ")
f = open(name,"r")
s2 = f.read()
print(s2)
f.close()

cv = CountVectorizer()
vectors = cv.fit_transform([s1,s2])

vector1 = vectors[0]
vector2 = vectors[1]

feature1 = pd.DataFrame(vector1.toarray(),columns = cv.get_feature_names_out())
feature2 = pd.DataFrame(vector2.toarray(),columns=cv.get_feature_names_out())

print(feature1)
print(feature2)

score = cosine_similarity(vector1,vector2)
score = score.flatten()

print(score*100)

