
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI

from backend.routes.ingestion import router as ingestion_router
from backend.routes.analytics import router as analytics_router
from backend.routes.machine_learning import router as ml_router
from backend.routes.segmentation import router as segmentation_router
from backend.routes.assistant import router as assistant_router
from backend.routes.explainability import router as explainability_router


app = FastAPI(
    title="Cognivis API",
    description="Intelligent Business Data Platform",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Welcome to Cognivis API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Cognivis"
    }


app.include_router(ingestion_router)
app.include_router(analytics_router)
app.include_router(ml_router)
app.include_router(segmentation_router)
app.include_router(assistant_router)
app.include_router(explainability_router)
