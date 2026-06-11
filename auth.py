from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from loguru import logger
from config import settings

_scheme = APIKeyHeader(name=settings.api_key_header, auto_error=False,
    description="API key for authentication. Enable with API_KEY_ENABLED=true.")

async def verify_api_key(api_key: str = Security(_scheme)) -> str:
    if not settings.api_key_enabled:
        return "anonymous"
    if not api_key:
        logger.warning("Rejected: missing API key")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"API key required in '{settings.api_key_header}' header.")
    if api_key not in settings.api_keys_list:
        logger.warning("Rejected: invalid API key")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key.")
    return api_key
