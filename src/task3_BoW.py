import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def bag_of_words(texts):
    # initializing countvectorizer
    vectorizer = CountVectorizer()
    
    # fitting and transform the texts
    bow_matrix = vectorizer.fit_transform(texts)
    
    # getting feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # converting to dataframe
    df = pd.DataFrame(bow_matrix.toarray(), columns=feature_names)
    
    return df


if __name__ == "__main__":
    texts = ["Converts a list of text strings into a Bag of Words representation", \
             "The words tha changed the strings",\
             "Your duty words of the heart",
             "The Bag full of strings"]
    print(bag_of_words(texts))