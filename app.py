from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import requests
import os
import json
import logging
import tempfile
import base64
from pathlib import Path
from typing import Optional, Dict, Any

# Configuration
LARGE_FILE_THRESHOLD = 1000000  # 1M characters
LARGE_FILE_TIMEOUT = 10800      # 3 hours
NORMAL_FILE_TIMEOUT = 300       # 5 minutes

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
                "target_language": target_language,
                "save_to_history": True  # Add this flag to indicate we want to save to history
            },
            timeout=10800  # 3 hours timeout so long-running tasks can complete
        )
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code, 
                detail=f"RAG service error: {response.text}"
            )
        
        # Get the response data
        result = response.json()
        
        # Handle PDF if present
        if result.get("pdf_base64"):
            # Save PDF data for potential download
            pdf_data = result.get("pdf_base64")
            
            # Create a temporary file for the PDF
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(base64.b64decode(pdf_data))
                pdf_path = tmp.name
            
            # Add the path to the result
            result["pdf_path"] = pdf_path
            
            # Remove the base64 data to reduce response size
            result.pop("pdf_base64", None)
            
            logger.info(f"Saved PDF to temporary file: {pdf_path}")
        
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

@app.get("/download-pdf/{filename}")
async def download_pdf(filename: str):
    """Download a generated PDF file"""
    try:
        # Security check - ensure the filename is a valid temporary file
        if not os.path.exists(filename) or not filename.endswith(".pdf"):
            raise HTTPException(status_code=404, detail="PDF file not found")
        
        return FileResponse(
            path=filename,
            filename=f"code_analysis_{Path(filename).stem}.pdf",
            media_type="application/pdf"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving PDF file: {e}")
        raise HTTPException(status_code=500, detail=f"Error serving PDF file: {str(e)}")

@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    target_language: str = Form("English")
):
    """Analyze code from uploaded file with support for multiple archive types"""
    temp_file_path = None
    
    try:
        content = await file.read()
        logger.info(f"Processing uploaded file: {file.filename}, size: {len(content)} bytes")
        
        # Define archive extensions
        archive_extensions = {'.zip', '.rar', '.7z', '.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz'}
        
        # Check if it's an archive file
        is_archive = False
        if file.filename:
            file_ext = Path(file.filename).suffix.lower()
            # Check for compound extensions like .tar.gz
            if file.filename.endswith(('.tar.gz', '.tar.bz2', '.tar.xz')):
                is_archive = True
            elif file_ext in archive_extensions:
                is_archive = True
        
        if is_archive:
            # Save archive file as binary
            file_suffix = Path(file.filename).suffix if file.filename else '.zip'
            with tempfile.NamedTemporaryFile(mode='wb', suffix=file_suffix, delete=False) as temp_file:
                temp_file.write(content)
                temp_file_path = temp_file.name
            
            logger.info(f"Archive file saved to: {temp_file_path}")
            
            # Always use large file processing for archives
            response = requests.post(
                f"{RAG_SERVICE_URL}/process-large-file",
                json={
                    "file_path": temp_file_path,
                    "target_language": target_language,
                    "filename": file.filename,  # Pass original filename
                    "save_to_history": True  # Add this flag
                },
                timeout=10800
            )
        else:
            # Handle regular text files (existing code)
            try:
                code = content.decode("utf-8")
            except UnicodeDecodeError:
                code = content.decode("latin-1")
            
            file_suffix = Path(file.filename).suffix if file.filename else '.txt'
            with tempfile.NamedTemporaryFile(mode='w', suffix=file_suffix, delete=False, encoding='utf-8') as temp_file:
                temp_file.write(code)
                temp_file_path = temp_file.name
            
            # Route based on size
            if len(code) > LARGE_FILE_THRESHOLD:
                response = requests.post(
                    f"{RAG_SERVICE_URL}/process-large-file",
                    json={
                        "file_path": temp_file_path,
                        "target_language": target_language,
                        "filename": file.filename,  # Pass original filename
                        "save_to_history": True  # Add this flag
                    },
                    timeout=10800
                )
            else:
                response = requests.post(
                    f"{RAG_SERVICE_URL}/process",
                    json={
                        "code": code,
                        "filename": file.filename,
                        "target_language": target_language,
                        "save_to_history": True  # Add this flag
                    },
                    timeout=300
                )
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code, 
                detail=f"RAG service error: {response.text}"
            )
        
        # Get the response data
        result = response.json()
        
        # Handle PDF if present
        if result.get("pdf_base64"):
            # Save PDF data for potential download
            pdf_data = result.get("pdf_base64")
            
            # Create a temporary file for the PDF
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(base64.b64decode(pdf_data))
                pdf_path = tmp.name
            
            # Add the path to the result
            result["pdf_path"] = pdf_path
            
            # Remove the base64 data to reduce response size
            result.pop("pdf_base64", None)
            
            logger.info(f"Saved PDF to temporary file: {pdf_path}")
        
        logger.info(f"Successfully processed file upload, returning result")
        return result
    
    except Exception as e:
        logger.error(f"Error processing file upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                logger.debug(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file {temp_file_path}: {e}")

# Enhanced history endpoints with better error handling and logging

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
        
        result = response.json()
        logger.info(f"Retrieved {len(result.get('history', []))} history items")
        return result
    except requests.RequestException as e:
        logger.error(f"RAG service unavailable: {str(e)}")
        raise HTTPException(status_code=503, detail=f"RAG service unavailable: {str(e)}")

@app.get("/history/search")
async def search_history(query: str = ""):
    """Search history items"""
    try:
        response = requests.get(
            f"{RAG_SERVICE_URL}/history/search", 
            params={"query": query},
            timeout=30
        )
        
        if response.status_code != 200:
            logger.error(f"RAG service error: {response.text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"RAG service error: {response.text}"
            )
        
        result = response.json()
        logger.info(f"Search for '{query}' returned {len(result.get('results', []))} results")
        return result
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
        
        logger.info(f"Retrieved history item: {session_id}")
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
        
        logger.info(f"Deleted history item: {session_id}")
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
        
        logger.info("Cleared all history")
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
            "download-pdf": "GET /download-pdf/{filename} - Download generated PDF",
            "health": "GET /health - Check API health",
            "history": "GET /history - Get analysis history",
             "history/search": "GET /history/search - Search history",
            "history/{id}": "GET /history/{id} - Get specific history item",
            "history/{id}": "DELETE /history/{id} - Delete history item",
            "history": "DELETE /history - Clear all history"
        },
        "documentation": "/docs"
    }

# Cleanup endpoint to remove temporary PDF files
@app.delete("/cleanup")
async def cleanup_temp_files():
    """Clean up temporary PDF files"""
    try:
        # Get all temporary PDF files
        temp_dir = tempfile.gettempdir()
        pdf_files = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) 
                    if f.endswith('.pdf') and os.path.isfile(os.path.join(temp_dir, f))]
        
        # Delete files
        deleted_count = 0
        for pdf_file in pdf_files:
            try:
                os.unlink(pdf_file)
                deleted_count += 1
            except Exception as e:
                logger.warning(f"Failed to delete {pdf_file}: {e}")
        
        logger.info(f"Cleaned up {deleted_count} temporary PDF files")
        return {"success": True, "deleted_files": deleted_count}
    
    except Exception as e:
        logger.error(f"Error cleaning up temporary files: {e}")
        raise HTTPException(status_code=500, detail=f"Error cleaning up temporary files: {str(e)}")

if __name__ == "__main__":
    # port = int(os.environ.get("PORT", 8000))
    port = int(8000)
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True, timeout_keep_alive=36000)