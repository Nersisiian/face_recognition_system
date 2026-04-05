from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="Face Recognition API 🚀")

app.include_router(router)

@app.get("/")
def root():
    return {"message": "Face Recognition API is running 🚀"}