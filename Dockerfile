# 使用 Miniconda 作為基礎映像檔
FROM continuumio/miniconda3:latest

# 設定工作目錄
WORKDIR /app

# 將環境檔複製進容器
COPY environment.yml .

# 💡 【溯的關鍵防線】：為容器內的 pip 注入 PyTorch 專屬的 CUDA 下載源
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121

# 依照你的 environment.yml 建立虛擬環境
RUN conda env create -f environment.yml

# 補裝微服務必備套件
RUN conda run -n ipi_defense pip install fastapi uvicorn pydantic

# 開放 8000 埠位供外部連線
EXPOSE 8000

# 啟動 FastAPI 伺服器
CMD ["conda", "run", "--no-capture-output", "-n", "ipi_defense", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
