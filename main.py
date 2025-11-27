from mediawikiapi import MediaWikiAPI

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")


mediawikiapi = MediaWikiAPI()

ny = mediawikiapi.page("New York (state)")

print(ny.links)


def embed_title(title: str) -> np.ndarray:
    return model.encode(title, normalize_embeddings=True)


print(embed_title("New York (state)"))