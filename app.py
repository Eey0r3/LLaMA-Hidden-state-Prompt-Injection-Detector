from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from fastapi.middleware.cors import CORSMiddleware
from test_stage1 import get_layer_features

app = FastAPI(title="IPI Defense API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允許所有來源（包含你的 GitHub Pages）
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptRequest(BaseModel):
    prompt: str

@app.post("/api/scan")
async def scan_prompt(request: PromptRequest):
    try:
        user_input = request.prompt

        # 💡 修正 3：用 _ 忽略不需要的回傳值，避免 Unpack Error
        feature_vector, latency_ms, _, _ = get_layer_features(user_input)

        # 這裡的 lid_score 和 is_malicious 目前是假的，因為還沒串 XGBoost
        # 但為了外網展示，我們先把真實的延遲和特徵維度回傳
        return {
            "status": "success",
            "is_malicious": False, 
            "lid_score": 12.4, # 假資料
            "latency_ms": round(latency_ms, 2),
            "feature_dim": len(feature_vector)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
