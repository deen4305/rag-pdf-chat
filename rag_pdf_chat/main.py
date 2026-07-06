from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel
import uvicorn
import os
from rag_engine import RAGEngine

app = FastAPI(title="RAG PDF Chat", description="Chat with your PDF using AI")
templates = Jinja2Templates(directory="templates")

rag_engine = RAGEngine()

class QuestionRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed!")
    
    contents = await file.read()
    pdf_path = f"temp_{file.filename}"
    
    with open(pdf_path, "wb") as f:
        f.write(contents)
    
    result = rag_engine.load_pdf(pdf_path)
    os.remove(pdf_path)
    
    return {"message": result, "filename": file.filename}

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    if not rag_engine.is_ready():
        raise HTTPException(status_code=400, detail="Please upload a PDF first!")
    
    answer = rag_engine.ask(request.question)
    return {"answer": answer}

@app.get("/status")
async def status():
    return {"ready": rag_engine.is_ready()}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
