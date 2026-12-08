import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

data = pd.read_csv("Code_6.csv")
text = " ".join(data["fruit"])

wc = WordCloud(
    background_color="white",
    width=600,
    height=400,
    colormap="inferno",
).generate(text)

plt.figure(figsize = (10,5))
plt.imshow(wc)
plt.axis("off")
plt.savefig("fruit.pdf")
plt.show()