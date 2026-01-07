from nltk import ngrams
from nltk.tokenize import word_tokenize
from collections import Counter
import nltk

nltk.download('punkt')


def generate_ngrams(text, n):
    # еokenize the text into words
    tokens = word_tokenize(text)
    
    # пeneratштп т-grams from the tokens
    n_grams = list(ngrams(tokens, n))
    
    return n_grams


def count_ngrams(ngrams):
    # frequency counter of n-grams
    ngram_counts = Counter(ngrams)
    
    return dict(ngram_counts)


text = "I love NLP and learning NLP techniques"

# generate bigrams
bigrams = generate_ngrams(text, 2)
print("Bigrams:", bigrams)

# count bigrams
bigram_counts = count_ngrams(bigrams)
print("Bigram counts:", bigram_counts)