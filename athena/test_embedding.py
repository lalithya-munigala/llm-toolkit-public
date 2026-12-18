from sentence_transformers import SentenceTransformer

# Load the embedding model (downloads once, then cached locally)
model = SentenceTransformer("all-MiniLM-L6-v2")

# A few example sentences
sentences = [
    "The cat sat on the mat.",
    "A feline rested on the rug.",
    "Machine learning uses neural networks.",
]

# Convert each sentence into an embedding (a vector of numbers)
embeddings = model.encode(sentences)

print("Shape of each embedding:", embeddings[0].shape)
print("\nFirst 10 numbers of sentence 1's embedding:")
print(embeddings[0][:10])

# Now compare similarity between sentences
from sentence_transformers import util

print("\nSimilarity between sentence 1 and 2 (similar meaning):")
print(util.cos_sim(embeddings[0], embeddings[1]))

print("\nSimilarity between sentence 1 and 3 (different meaning):")
print(util.cos_sim(embeddings[0], embeddings[2]))