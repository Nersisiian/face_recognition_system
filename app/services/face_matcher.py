import numpy as np

def match_face(embedding, database, threshold=0.6):
    best_match = None
    best_distance = float("inf")
    for name, db_embedding in database.items():
        distance = np.linalg.norm(embedding - db_embedding)
        if distance < best_distance:
            best_distance = distance
            best_match = name
    if best_distance < threshold:
        return best_match
    return "Unknown"