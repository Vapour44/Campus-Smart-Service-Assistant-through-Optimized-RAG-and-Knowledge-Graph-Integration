import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import ROOT
from .generation import DependencyUnavailable, generate_answer
from .retrieval import retrieve
from .schemas import AskRequest, AskResponse
from .storage import log_request

logger = logging.getLogger(__name__)
app = FastAPI(title="Campus Smart Service Assistant", version="0.1.0")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "app" / "templates")


@app.get("/", response_class=HTMLResponse)
def chat(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(ROOT / "app" / "static" / "favicon.ico", media_type="image/x-icon")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    malformed = any(error["type"] == "json_invalid" for error in exc.errors())
    # Omit submitted field values and raw request bodies from error responses.
    return JSONResponse(status_code=400 if malformed else 422, content={"detail": {
        "code": "MALFORMED_JSON" if malformed else "VALIDATION_ERROR",
        "message": "Invalid JSON body." if malformed else "Please check your request fields.",
        "fields": [{"field": ".".join(str(value) for value in error["loc"]), "message": error["msg"]}
                   for error in exc.errors()],
    }})


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    request_id = uuid4()
    start = perf_counter()
    count = 0
    status = 200
    try:
        evidence = retrieve(payload.query)
        answer, sources = generate_answer(payload.query, payload.language, evidence)
        count = len(sources)
        return AskResponse(answer=answer, sources=sources, request_id=request_id)
    except DependencyUnavailable as exc:
        status = 503
        raise HTTPException(status_code=status, detail={"code": "DEPENDENCY_UNAVAILABLE",
                            "message": str(exc), "request_id": str(request_id)}) from None
    except Exception:
        status = 503
        # Avoid logging questions, source content, prompts, credentials or third-party payloads.
        logger.error("Retrieval dependency unavailable. request_id=%s", request_id)
        raise HTTPException(status_code=status, detail={"code": "DEPENDENCY_UNAVAILABLE",
                            "message": "The retrieval service is currently unavailable.",
                            "request_id": str(request_id)}) from None
    finally:
        try:
            log_request(str(request_id), (perf_counter() - start) * 1000, count, status)
        except Exception:
            logger.warning("Could not write retrieval audit record. request_id=%s", request_id)
