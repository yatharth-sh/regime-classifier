"""The website. Run it with:  python app.py   then open http://127.0.0.1:8000

Two pages (in web/):
    index.html  - Results: current prediction, model accuracy, backtest
    train.html  - Train:   train a new model and watch the log
"""
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import jobs
from src.results import get_results, model_info

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="Market Regime Classifier")


class TrainRequest(BaseModel):
    quick: bool = False       # True = small 2 x 2 grid, False = full 4 x 4 grid
    refresh: bool = False     # True = download fresh market data first


@app.get("/api/results")
def results():
    data = get_results()
    if data is None:
        raise HTTPException(404, "No trained model yet. Open the Train page first.")
    return data


@app.get("/api/model")
def model():
    return model_info()


@app.post("/api/train")
def train(req: TrainRequest):
    if not jobs.start(quick=req.quick, refresh=req.refresh):
        raise HTTPException(409, "Training is already running.")
    return {"started": True}


@app.get("/api/train/status")
def train_status():
    return jobs.status()


# the two HTML pages (must be mounted last)
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


if __name__ == "__main__":
    url = "http://127.0.0.1:8000"
    print(f"Open {url} in your browser (press Ctrl+C here to stop).")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
