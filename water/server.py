import os
import json
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional
from agent import WaterQualityAgent

app = FastAPI(title="Water Quality Classification & Risk Assessment AI Agent")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Initialize AI Agent
agent = WaterQualityAgent(model_dir=os.path.join(BASE_DIR, "models"))

# Mount static directory
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

class WaterSampleInput(BaseModel):
    ph: float
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return "<h1>Water Quality AI Agent API is running</h1>"

@app.post("/api/analyze")
async def analyze_sample(sample: WaterSampleInput):
    try:
        sample_dict = sample.model_dump()
        result = agent.evaluate_risk(sample_dict)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/batch")
async def process_batch(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)
        results = []
        for idx, row in df.iterrows():
            sample_dict = row.to_dict()
            res = agent.evaluate_risk(sample_dict)
            res_row = sample_dict.copy()
            res_row['Risk_Score'] = res['risk_score']
            res_row['Risk_Level'] = res['risk_level']
            res_row['Potability_Prediction'] = res['potability_prediction']
            res_row['Ensemble_Probability'] = res['model_probabilities'].get('Ensemble', 0.5)
            results.append(res_row)
        return {"status": "success", "total_samples": len(results), "data": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process batch CSV: {str(e)}")

@app.get("/api/benchmark")
async def get_benchmark():
    metrics_path = os.path.join(BASE_DIR, "output", "benchmark_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        return {"status": "success", "metrics": metrics}
    else:
        return {"status": "error", "message": "Benchmark metrics not found"}

@app.get("/api/plots/{plot_name}")
async def get_plot(plot_name: str):
    file_path = os.path.join(BASE_DIR, "output", plot_name)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="Plot image not found")

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    import time

    def open_browser():
        time.sleep(1.0)
        webbrowser.open("http://127.0.0.1:8000")

    threading.Thread(target=open_browser, daemon=True).start()
    print("=======================================================")
    print(" Water Quality AI Agent Server starting...")
    print(" Dashboard URL: http://127.0.0.1:8000 or http://localhost:8000")
    print("=======================================================")
    uvicorn.run(app, host="0.0.0.0", port=8000)
