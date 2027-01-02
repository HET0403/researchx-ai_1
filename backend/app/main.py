
import logging

from fastapi import FastAPI
from backend.app.api.routes.research import router as research_router
from backend.app.config import get_settings
from backend.app.api.routes.llm import router as llm_router
from backend.app.api.routes.research_memory import (
    router as research_memory_router,
)
from backend.app.api.routes.reports import router as reports_router
settings = get_settings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Autonomous Research and Evidence Intelligence Platform",
    debug=settings.debug
)

app.include_router(research_memory_router)
app.include_router(reports_router)


@app.get("/", tags=["System"])
async def root():
    return {
        "message": "Welcome to ResearchX AI",
        "version": settings.app_version,
        "status": "running"
    }


@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name
    }


app.include_router(llm_router)
app.include_router(research_router)