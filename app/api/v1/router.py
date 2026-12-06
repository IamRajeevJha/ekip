from fastapi import APIRouter

from app.api.v1.documents import router as documents_router
from app.api.v1.chunking import router as chunking_router
from app.api.v1.indexing import router as indexing_router
from app.api.v1.chat import router as chat_router

api_router = APIRouter()
api_router.include_router(documents_router)
api_router.include_router(chunking_router)
api_router.include_router(indexing_router)
api_router.include_router(chat_router)
