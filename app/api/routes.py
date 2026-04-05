from fastapi import APIRouter, UploadFile, File
import numpy as np
import cv2

from app.services.face_detector import detect_faces
from app.services.face_encoder import encode_face
from app.services.face_matcher import match_face

router = APIRouter()

# Заглушка базы пользователей
database = {}

@router.get("/health")
def health_check():
    return {"status": "ok"}

@router.post("/detect-face/")
async def detect_face(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        return {"error": "Invalid image"}

    faces = detect_faces(image)
    result = [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for (x, y, w, h) in faces]

    return {"faces_detected": len(result), "faces": result}

@router.post("/add-user/")
async def add_user(name: str, file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    embedding = encode_face(image)
    if embedding is None:
        return {"error": "Face not found"}

    database[name] = embedding.tolist()
    return {"message": f"{name} added successfully"}

@router.post("/recognize/")
async def recognize(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    embedding = encode_face(image)
    if embedding is None:
        return {"error": "Face not found"}

    result = match_face(embedding, database)
    return {"result": result}