import pandas as pd
import fasttext # pip install fasttext-wheel
import urllib.request
import numpy as np

# one-time download of lang-detection model
url = 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz'
urllib.request.urlretrieve(url, 'lid.176.ftz')

# load model
model = fasttext.load_model('lid.176.ftz') 

def is_english(text):
    # if empty return false
    if pd.isna(text) or str(text).strip() == '':
        return False
    
    clean_text = str(text).replace('\n', ' ').strip()

    # predict the language using model.predict(text, k = top prediction)
    prediction = model.predict(clean_text, k=1)

    # the language prediction will return as __label__<language>, replace __label__
    language = prediction[0][0].replace('__label__', '')
    
    # return language if its english
    return language == 'en'

# read the csv
df = pd.read_csv('traintweets.csv')
# process each row
# author_handle,tweet_content,views,likes,retweets,replies,tweet_created_date,scraped_date,game
for idx, row in df.iterrows():
    if not is_english(row['tweet_content']):
        # clear rows if is_english false (non-english)
        df.loc[idx,0:9]= "NaN"

# terminal results 
all_tweets = len(df)
non_eng_tweets = (df.iloc[:,0] == "NaN").sum()
print(f"total tweets: {all_tweets}")
print(f"non-eng tweets: {non_eng_tweets}")

# ssave contents to new file
df.to_csv('cleaned_tweets.csv', index=False)