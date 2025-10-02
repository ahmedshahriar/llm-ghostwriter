from core.infrastructure.inference_pipeline_api import app  # noqa
from core.settings import settings

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "tools.ml_service:app",
        host=settings.UVICORN_HOST,
        port=settings.UVICORN_PORT,
        reload=settings.UVICORN_RELOAD,
    )
