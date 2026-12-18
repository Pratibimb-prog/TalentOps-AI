from contextlib import asynccontextmanager
from fastapi import FastAPI
from .api import router as api_router
from .services.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="CV Guru API", lifespan=lifespan)
app.include_router(api_router)
