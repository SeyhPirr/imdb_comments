
from src.preprocessing import clean_text

def tokenize(text:str) -> list:
    return text.split()

def build_vocab(texts: list) -> dict:
    vocab = {} 
    index = 0

    for text in texts:
        for word in tokenize(text):
            if word not in vocab:
                vocab[word] = index
                index +=1
    
    return vocab 

def encode_bow(text: str, vocab) -> list:
    vector = [0] *len(vocab)

    for word in tokenize(text):
        if word in vocab:
            vector[vocab[word]] +=1
    return vector

if __name__ == "__main__":
    texts = ["i loved it", "amazing movie i loved", "wow amazing"]
    vocab = build_vocab(texts)
    print("Vocab:", vocab)

    vec = encode_bow("i loved loved movie", vocab)
    print("Vector:", vec)
