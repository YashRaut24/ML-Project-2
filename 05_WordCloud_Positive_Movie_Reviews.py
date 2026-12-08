import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

data = pd.read_csv("Book1.csv")
data = data[data.result == "positive"]
text = " ".join(data["review"])

wc = WordCloud(
    background_color="white",
    width=600,
    height=400,
    colormap="inferno",
    max_words=24
).generate(text)

plt.figure(figsize=(10,5))
plt.imshow(wc)
plt.axis("off")
plt.savefig("movie.pdf")
plt.show()