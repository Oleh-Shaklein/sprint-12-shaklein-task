from gensim.models import Word2Vec
import nltk

nltk.download('punkt')

# set example sentences
sentences = [
    ['i', 'love', 'nlp'],
    ['nlp', 'is', 'fun'],
    ['deep', 'learning', 'is', 'a', 'subset', 'of', 'machine', 'learning'],
    ['machine', 'learning', 'is', 'fun'],
    ['nlp', 'can', 'be', 'challenging'],
    ['artificial', 'intelligence', 'is', 'related', 'to', 'nlp']
]


# training word2vec model
def train_word2vec(sentences):
    # vector_size - dimensionality of word vectors
    # window: max distance between current and predicted word
    # min_count: ignores words with frequency less than this
    # sg: training algorithm
    model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4, sg=0)
    
    return model


# finding similar words function
def find_similar_words(model, word):
    # getting most similar words (default top 10)
    similar_words = model.wv.most_similar(word, topn=10)
    
    return similar_words


# training word2vec model on the sentences
model = train_word2vec(sentences)


similar_words = find_similar_words(model, 'nlp')
print("Words similar to 'nlp':")
for word, score in similar_words:
    print(f"{word}: {score:.4f}")

similar_words = find_similar_words(model, 'learning')
print("\nWords similar to 'learning':")
for word, score in similar_words:
    print(f"{word}: {score:.4f}")