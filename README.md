

# NLP Metric Showdown: Euclidean vs. Cosine Similarity

This project compares two popular distance metrics—**Euclidean Distance** and **Cosine Similarity**—for classifying sentiment in IMDb movie reviews.

I built a custom **Centroid Classifier** using TF-IDF to see how "The Curse of Dimensionality" actually affects model performance as you increase the vocabulary size.

## ⚠️ The Problem (Why I built this)
I initially attempted to implement TF-IDF vectorization from scratch. However, creating a dense matrix for 50,000 reviews $\times$ 20,000 words required ~8GB+ of RAM, causing my local machine to crash.

**The Solution:** I switched to `scikit-learn` to utilize **Sparse Matrices** (CSR format), which only stores non-zero values. This reduced memory usage from gigabytes to megabytes, allowing the experiment to run on a standard laptop.

## 🧪 The Experiment
I ran a loop to test the accuracy of both metrics at different dimensions (vocabulary sizes), ranging from just the top 100 words to the top 20,000 words.

**The Hypothesis:** Euclidean distance should struggle in high dimensions because it is sensitive to document length, while Cosine Similarity should improve.

### Results
| Dimensions (Features) | Euclidean Accuracy | Cosine Accuracy | Difference |
| :--- | :--- | :--- | :--- |
| **100** | 70.40% | 70.58% | ~0.1% |
| **1,000** | 79.74% | 80.58% | ~0.8% |
| **5,000** | 80.36% | 82.13% | ~1.7% |
| **20,000** | **80.07%** | **82.54%** | **2.5%** |

**Observation:** As predicted, Cosine Similarity kept improving as I added more unique words. Euclidean Distance peaked at 5k words and actually got *worse* at 20k.

## 🧠 What I Learned (The Math)

### 1. Why Euclidean Failed
Euclidean distance measures the "physical" distance between points. In a sparse matrix, a short review (10 words) and a long review (500 words) are mathematically far apart, even if they are both positive. The **magnitude** (length) of the vector creates noise.

### 2. Why Cosine Won
Cosine Similarity measures the **angle**. It doesn't care if a vector is long or short; it only cares about the direction (the ratio of words). In high dimensions (20k), unrelated documents become **orthogonal** (90 degrees, 0 overlap), making the separation between "Positive" and "Negative" much sharper.

### 3. The "Fix"
I discovered that if you **L2 Normalize** the centroids (force them to a length of 1), Euclidean Distance becomes mathematically identical to Cosine Similarity.
*   *Before Normalization:* Euclidean 80.07%
*   *After Normalization:* Euclidean 82.54% (Exact match to Cosine)

## 💻 Tech Stack
*   **Python**
*   **Scikit-Learn:** TfidfVectorizer, Pairwise distances
*   **NumPy:** Matrix operations
*   **Pandas:** Data handling
*   **Matplotlib:** Visualization

## 🚀 How to Run
```bash
git clone https://github.com/yourusername/nlp-metric-comparison.git
pip install -r requirements.txt
jupyter notebook sentiment_analysis.ipynb
```