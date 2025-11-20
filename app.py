from fastapi import FastAPI

from main import answer_query

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Hello, FastAPI!"}


@app.get("/question")
def answer(qsn: str):
    video_id = "OYvlznJ4IZQ"
    answer = answer_query(video_id, qsn)
    return answer
