"""async def vs def, side by side.

Try this with a load tool, or just open 5 browser tabs at once:
  /demo/sync-sleep    def + time.sleep      -> runs in a thread pool, blocks a worker thread
  /demo/async-sleep   async def + asyncio   -> waits without blocking anything
  /demo/async-wrong   async def + time.sleep -> blocks the whole event loop: never do this
"""
import asyncio
import time

from fastapi import APIRouter

router = APIRouter(prefix="/demo", tags=["async demo"])


@router.get("/sync-sleep")
def sync_sleep():
    time.sleep(1)
    return {"kind": "def + time.sleep (fine: FastAPI runs it in a thread)"}


@router.get("/async-sleep")
async def async_sleep():
    await asyncio.sleep(1)
    return {"kind": "async def + await asyncio.sleep (best for I/O)"}


@router.get("/async-wrong")
async def async_wrong():
    time.sleep(1)  # blocking call inside async def: freezes every other request
    return {"kind": "async def + time.sleep (blocks the event loop)"}


@router.get("/fan-out")
async def fan_out():
    """Three 1-second waits done concurrently take about 1 second, not 3."""
    start = time.perf_counter()
    await asyncio.gather(*(asyncio.sleep(1) for _ in range(3)))
    return {"seconds": round(time.perf_counter() - start, 2)}
