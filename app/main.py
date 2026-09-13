from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.llm import LLMError
from app.parser import ParseError, extract_text
from app.summarizer import summarize

app = FastAPI(title="Summarizer Agent", description="Self-hosted text/file summarizer")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.post("/api/summarize/text")
def summarize_text(payload: dict):
    text = (payload or {}).get("text", "")
    length = (payload or {}).get("length", "medium")

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="No text provided.")

    try:
        result = summarize(text, length=length)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return result


@app.post("/api/summarize/file")
async def summarize_file(file: UploadFile = File(...), length: str = Form("medium")):
    content = await file.read()

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 20MB).")

    try:
        text = extract_text(file.filename, content)
    except ParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        result = summarize(text, length=length)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    result["filename"] = file.filename
    return result


@app.get("/api/health")
def health():
    return {"status": "ok"}
