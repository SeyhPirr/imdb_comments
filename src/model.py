import math

def compute_centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []

    dimension= len(vectors[0])
    centroid = [0.0] * dimension

    for vec in vectors:
        for i, val in enumerate(vec):
            centroid[i] += val
        
    total_docs = len(vectors)
    centroid =[ v/total_docs for v in centroid]

    return centroid

def cosine_similarity(vec1: list, vec2: list) -> float:

    dot_product = 0.0
    for a, b in zip(vec1, vec2):
        dot_product += a * b

    magnitude_vec1 = math.sqrt(sum(a * a for a in vec1))
    magnitude_vec2 = math.sqrt(sum(b * b for b in vec2))

    denominator = magnitude_vec1 * magnitude_vec2
    if denominator == 0:
        return 0.0

    similarity = dot_product / denominator
    return similarity




def euclidean_distance(vec1: list, vec2: list) -> float:
    """Compute Euclidean distance between two equal-length vectors."""
    
    # Step 1: Sum squared differences of each dimension
    total = 0.0
    for a, b in zip(vec1, vec2):
        difference = a - b
        total += difference * difference

    # Step 2: Square root → final distance
    distance = math.sqrt(total)

    return distance



def predict_cosine(tfidf_vector, pos_centroid, neg_centroid):
    sim_pos = cosine_similarity(tfidf_vector, pos_centroid)
    sim_neg = cosine_similarity(tfidf_vector, neg_centroid)
    
    return "positive" if sim_pos > sim_neg else "negative"


def predict_euclid(tfidf_vector, pos_centroid, neg_centroid):
    dist_pos = euclidean_distance(tfidf_vector, pos_centroid)
    dist_neg = euclidean_distance(tfidf_vector, neg_centroid)
    
    return "positive" if dist_pos < dist_neg else "negative"