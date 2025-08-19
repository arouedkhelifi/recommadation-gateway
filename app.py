from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import requests
import os
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="LangGraph RAG API Gateway")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# RAG service URL (use environment variable in production)
RAG_SERVICE_URL = os.environ.get("RAG_SERVICE_URL", "http://127.0.0.1:5000")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Also check RAG service health
        rag_health = requests.get(f"{RAG_SERVICE_URL}/health", timeout=5)
        rag_status = "healthy" if rag_health.status_code == 200 else "unhealthy"
    except requests.RequestException:
        rag_status = "unavailable"
    
    return {
        "status": "healthy", 
        "service": "rag_api_gateway",
        "rag_service": rag_status
    }

@app.post("/analyze")
async def analyze_code(request: Request):
    """
    Analyze code via JSON request
    
    Accepts raw JSON and extracts the necessary fields
    """
    try:
        # Get the raw request body
        body = await request.json()
        logger.info(f"Received request body: {body}")
        
        # Extract the required fields
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        
        # Extract code
        code = body.get("code")
        if not code or not isinstance(code, str):
            raise HTTPException(status_code=400, detail="Field 'code' must be a non-empty string")
        
        # Extract optional fields
        filename = body.get("filename") or "code_snippet.txt"
        if filename is None:
            filename = "code_snippet.txt"
            
        target_language = body.get("target_language") or "English"
        
        # Log the extracted data
        logger.info(f"Extracted data - code: {code[:20]}..., filename: {filename}, language: {target_language}")
        
        # Forward the request to the RAG service
        response = requests.post(
            f"{RAG_SERVICE_URL}/process",
            json={
                "code": code,
                "filename": filename,
                "target_language": target_language
            },
            timeout=60  # Longer timeout for processing
        )
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code, 
                detail=f"RAG service error: {response.text}"
            )
        
        # Return the RAG service response directly
        result = response.json()
        logger.info(f"Successfully processed request, returning result")
        return result
    
    except json.JSONDecodeError:
        logger.error("Invalid JSON in request body")
        raise HTTPException(status_code=400, detail="Invalid JSON in request body")
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    target_language: str = Form("English")
):
    """Analyze code from uploaded file"""
    try:
        # Read file content
        content = await file.read()
        
        # Try to decode as UTF-8, fallback to latin-1
        try:
            code = content.decode("utf-8")
        except UnicodeDecodeError:
            code = content.decode("latin-1")
        
        logger.info(f"Processing uploaded file: {file.filename}, size: {len(code)} chars")
        
        # Forward to RAG service
        response = requests.post(
            f"{RAG_SERVICE_URL}/process",
            json={
                "code": code,
                "filename": file.filename,
                "target_language": target_language
            },
            timeout=60
        )
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code, 
                detail=f"RAG service error: {response.text}"
            )
        
        result = response.json()
        logger.info(f"Successfully processed file upload, returning result")
        return result
    
    except Exception as e:
        logger.error(f"Error processing file upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def get_history():
    """Get analysis history from RAG service"""
    try:
        response = requests.get(f"{RAG_SERVICE_URL}/history", timeout=30)
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"RAG service error: {response.text}"
            )
        
        return response.json()
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")

@app.get("/history/{session_id}")
async def get_history_item(session_id: str):
    """Get specific history item from RAG service"""
    try:
        response = requests.get(f"{RAG_SERVICE_URL}/history/{session_id}", timeout=30)
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"RAG service error: {response.text}"
            )
        
        return response.json()
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")

@app.delete("/history/{session_id}")
async def delete_history_item(session_id: str):
    """Delete specific history item via RAG service"""
    try:
        response = requests.delete(f"{RAG_SERVICE_URL}/history/{session_id}", timeout=30)
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"RAG service error: {response.text}"
            )
        
        return response.json()
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")

@app.delete("/history")
async def clear_history():
    """Clear all history via RAG service"""
    try:
        response = requests.delete(f"{RAG_SERVICE_URL}/history", timeout=30)
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"RAG service error: {response.text}"
            )
        
        return response.json()
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")
    
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Code Analysis API Gateway",
        "endpoints": {
            "analyze": "POST /analyze - Analyze code via JSON",
            "upload": "POST /upload - Analyze code via file upload",
            "health": "GET /health - Check API health"
        },
        "documentation": "/docs"
    }

if __name__ == "__main__":
    # port = int(os.environ.get("PORT", 8000))
    port = int(8000)
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
