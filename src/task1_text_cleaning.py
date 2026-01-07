import re
from nltk.tokenize import word_tokenize


def clean_and_tokenize(text):
    # removing punctuation with regex 
    cleaned_text = re.sub(r'[^\w\s]', '', text)
    
    # convert to lowercase
    cleaned_text = cleaned_text.lower()
    
    # and tokenize the text
    tokens = word_tokenize(cleaned_text)
    
    return tokens


if __name__ == "__main__":
    print(clean_and_tokenize("Cleans the input text by removing punctuation and converting it to lowercase, \
    then tokenizes it into individual words."))