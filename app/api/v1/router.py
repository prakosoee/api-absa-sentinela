"""
API v1 router
"""
from fastapi import APIRouter
from app.api.v1.endpoints import absa

router = APIRouter()

# Include endpoint routers
router.include_router(absa.router, tags=["ABSA"])
