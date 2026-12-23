from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/health")


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "live"}


@router.get("/ready")
async def ready(request: Request) -> dict[str, str]:
    if not hasattr(request.app.state, "container"):
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {"status": "ready"}
