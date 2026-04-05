import face_recognition

def encode_face(image):
    rgb = image[:, :, ::-1]  # BGR → RGB
    encodings = face_recognition.face_encodings(rgb)
    if len(encodings) > 0:
        return encodings[0]
    return None