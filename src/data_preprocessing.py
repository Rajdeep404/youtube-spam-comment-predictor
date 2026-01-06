import pandas as pd
import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = text.split()
    stop_words = stopwords.words('english')
    return " ".join([word for word in tokens if word not in stop_words])

def load_and_preprocess():
    df = pd.read_csv("dataset/YoutubeSpamMergedData.csv")
    df['clean_comment'] = df['CONTENT'].apply(clean_text)
    return df

if __name__ == "__main__":
    df = load_and_preprocess()
    print(df.head())
