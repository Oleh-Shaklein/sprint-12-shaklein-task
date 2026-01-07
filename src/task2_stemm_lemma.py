from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk

# download required resources
nltk.download('punkt')
nltk.download('wordnet')


def stem_and_lemmatize(tokens):
    # initialize stemmer and lemmatizer
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    
    # apply stemming to each token
    stemmed = [stemmer.stem(token) for token in tokens]
    
    # apply lemmatization to each token
    lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
    
    return {
        "original": tokens,
        "stemmed": stemmed,
        "lemmatized": lemmatized
    }


if __name__ == "__main__":
    print(stem_and_lemmatize(['goes', 'worlds', 'done', 'being', 'undefined']))