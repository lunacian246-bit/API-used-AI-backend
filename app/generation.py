import asyncio


class GenerationManager:
    def __init__(self) -> None:
        self._active: set[str] = set()
        self._lock = asyncio.Lock()

    async def start(self, generation_id: str) -> bool:
        async with self._lock:
            if generation_id in self._active:
                return False
            self._active.add(generation_id)
            return True

    async def finish(self, generation_id: str) -> None:
        async with self._lock:
            self._active.discard(generation_id)
