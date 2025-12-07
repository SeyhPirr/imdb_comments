import math
from src.vocab import build_vocab, encode_bow

def compute_tf(bow_vector: list) -> list:
    total_words = sum(bow_vector)

    tf_vector = []

    if total_words == 0:
        return [0] * len(bow_vector)
    
    for count in bow_vector:
        frequency= count/total_words
        tf_vector.append(frequency)

    return tf_vector

def compute_idf(all_docs_bow: list) -> list:

    total_docs = len(all_docs_bow)
    vocab_size = len(all_docs_bow[0])

    idf_values= []

    for word_index in range(vocab_size):
        doc_count= 0

        for doc_vector in all_docs_bow:
            if doc_vector[word_index] > 0:
                doc_count += 1 
        
        idf = math.log(total_docs / (1 + doc_count))
        idf_values.append(idf)
    return idf_values

def compute_tfidf(tf: list, idf: list) -> list:
    return [tf[i] * idf[i] for i in range(len(tf))]


def vectorize_tfidf(texts: list, vocab: dict, return_sparse: bool = False):
    bows = [encode_bow(text, vocab) for text in texts]
    print("bows:",bows)
   
    tf_vectors = [compute_tf(bow) for bow in bows]

    print(tf_vectors)

    idf_vector = compute_idf(bows)

    tfidf_vectors = []

    for tf_vec in tf_vectors:
        tfidf = compute_tfidf(tf_vec,idf_vector)
        if return_sparse:
            sparse_vector = {}
            for index, value in enumerate(tfidf):
                if value != 0.0:
                    sparse_vector[index] = value 
            tfidf_vectors.append(sparse_vector)
        else:
            tfidf_vectors.append(tfidf)
    return tfidf_vectors, idf_vector




if __name__ == "__main__":
    texts = [
        "i loved it",
        "amazing movie i loved",
        "wow amazing"
    ]
    # build a tiny vocab for test
    vocab = build_vocab(texts)  
    tfidf_vecs, idf = vectorize_tfidf(texts, vocab, return_sparse=False)
    print("vocab:", vocab)
    print("idf:", idf)
    print("tf-idf vectors:")
    for v in tfidf_vecs:
        print(v)