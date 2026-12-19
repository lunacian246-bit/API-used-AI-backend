import logging
import json
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth import AuthService, InvalidCredentialsError
from app.crypto import UserIdCrypto
from app.models import StoredUser, UserRole
from app.schemas import (
    CreateUserRequest,
    DeleteUserRequest,
    EditUserRequest,
    LoginRequest,
    AuditResponse,
    ChatRequest,
    ModelResponse,
    RefreshRequest,
    TokenResponse,
    UserResponse,
    UserStatusRequest,
)
from app.settings import Settings
from app.generation import GenerationManager
from app.model_config import AVAILABLE_MODELS, AVAILABLE_MODEL_IDS, validate_model_id
from app.providers import AIProvider, GeminiProvider, ProviderError
from app.admin_storage import JsonAdminStore, AuditRecord
from app.storage import (
    DuplicateUserError,
    JsonUserStore,
    LastActiveAdminError,
    StorageBusyError,
    StorageError,
    UserNotFoundError,
)

logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)


def format_sse(event_type: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {payload}\n\n"


def create_app(settings: Settings | None = None, provider: AIProvider | None = None) -> FastAPI:
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        encryption_key, lookup_key, jwt_secret_key = app_settings.security_key_bytes()
        crypto = UserIdCrypto(
            encryption_key,
            lookup_key,
        )
        store = JsonUserStore(
            app_settings.data_dir,
            crypto,
            app_settings.storage_lock_timeout_seconds,
        )
        try:
            store.initialize()
        except StorageError:
            logger.error("User JSON storage initialization failed.")
            raise

        auth = AuthService(app_settings, store, crypto, jwt_secret_key)
        if app_settings.initial_admin_user_id is not None:
            initial_password = app_settings.initial_admin_password
            if initial_password is None:
                raise RuntimeError("Initial admin credentials are incomplete.")
            result = auth.bootstrap_initial_admin(
                app_settings.initial_admin_user_id,
                initial_password.get_secret_value(),
            )
            if result == "users_exist":
                raise RuntimeError(
                    "Initial admin bootstrap was refused because the user store is not empty."
                )
        if app_settings.environment == "production" and not store.has_active_admin():
            raise RuntimeError(
                "No active admin exists. Configure initial admin credentials or restore the user store."
            )

        application.state.settings = app_settings
        application.state.store = store
        application.state.auth = auth
        application.state.generations = GenerationManager()
        admin_store = JsonAdminStore(app_settings.data_dir, app_settings.storage_lock_timeout_seconds)
        admin_store.initialize()
        application.state.admin_store = admin_store
        if provider is not None:
            application.state.provider = provider
        elif app_settings.gemini_api_key is not None:
            application.state.provider = GeminiProvider(
                app_settings.gemini_api_key.get_secret_value(),
                app_settings.gemini_timeout_seconds,
            )
        else:
            application.state.provider = None
        try:
            yield
        finally:
            active_provider = application.state.provider
            if active_provider is not None:
                await active_provider.aclose()

    app = FastAPI(title="Personal AI Chat API", version="0.6.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.allowed_frontend_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.exception_handler(StorageBusyError)
    async def storage_busy_handler(_: Request, __: StorageBusyError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "User storage is busy; retry the request."},
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(StorageError)
    async def storage_error_handler(_: Request, __: StorageError) -> JSONResponse:
        logger.error("A user storage operation failed.")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "User storage is unavailable."},
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        details = [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": details},
        )

    def get_auth(request: Request) -> AuthService:
        return request.app.state.auth

    def get_current_user(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None,
            Depends(bearer_scheme),
        ],
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> tuple[StoredUser, str]:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            return auth.authenticate_access_token(credentials.credentials)
        except InvalidCredentialsError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    def require_admin(
        identity: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
    ) -> tuple[StoredUser, str]:
        user, session_id = identity
        if user.role is not UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin role required.",
            )
        return user, session_id

    def append_audit(
        request: Request,
        administrator: StoredUser,
        action: str,
        target: StoredUser | None = None,
        result: Literal["success", "failure"] = "success",
        detail: str = "",
    ) -> None:
        store: JsonUserStore = request.app.state.store
        admin_store: JsonAdminStore = request.app.state.admin_store
        target_id = store.decrypt_user_id(target) if target is not None else None
        admin_store.append_audit(AuditRecord(
            timestamp=datetime.now(timezone.utc),
            administrator_lookup_hash=administrator.user_id_lookup_hash,
            action=action,
            target_lookup_hash=target.user_id_lookup_hash if target is not None else None,
            target_user_id=target_id,
            result=result,
            detail=detail,
        ))

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"name": "Personal AI Chat API", "status": "running"}

    @app.get("/health")
    async def health() -> dict[str, str | int]:
        return {"status": "ok", "phase": 6}

    @app.get("/api/models", response_model=list[ModelResponse])
    async def list_models(
        _: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
    ) -> list[dict]:
        return [
            {
                "id": model.id,
                "display_name": model.display_name,
                "provider": model.provider,
            }
            for model in AVAILABLE_MODELS
        ]

    @app.post("/api/chat/stream")
    async def chat_stream(
        payload: ChatRequest,
        request: Request,
        identity: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
    ) -> StreamingResponse:
        try:
            model = validate_model_id(payload.model, app_settings.gemini_default_model)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        provider: AIProvider | None = request.app.state.provider
        if provider is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gemini integration is not configured.",
            )

        generations: GenerationManager = request.app.state.generations
        if not await generations.start(payload.generation_id):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This generation is already in progress.",
            )
        admin_store: JsonAdminStore = request.app.state.admin_store
        user = identity[0]
        admin_store.record_usage_started(
            payload.generation_id,
            user.user_id_lookup_hash,
            model,
        )
        usage_totals = {"input": 0, "output": 0}

        context_messages = [
            {"role": message.role, "content": message.content}
            for message in payload.messages[-app_settings.gemini_context_messages:]
        ]
        if not any(message["role"] == "system" for message in context_messages):
            context_messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Respond accurately and concisely.",
                },
                *context_messages,
            ]
        else:
            context_messages = [
                {"role": message.role, "content": message.content}
                for message in context_messages
            ]

        async def event_stream() -> AsyncIterator[str]:
            try:
                yield format_sse("start", {"generation_id": payload.generation_id, "model": model})
                async for event in provider.stream_chat(model, context_messages):
                    if await request.is_disconnected():
                        admin_store.update_usage(
                            payload.generation_id,
                            "cancelled",
                            usage_totals["input"],
                            usage_totals["output"],
                        )
                        break
                    if event.type == "usage":
                        usage_totals["input"] = int(event.data.get("input_tokens", 0))
                        usage_totals["output"] = int(event.data.get("output_tokens", 0))
                    yield format_sse(event.type, event.data)
                else:
                    if not await request.is_disconnected():
                        yield format_sse("done", {"generation_id": payload.generation_id})
                        admin_store.update_usage(
                            payload.generation_id,
                            "completed",
                            usage_totals["input"],
                            usage_totals["output"],
                        )
            except ProviderError as exc:
                yield format_sse(
                    "error",
                    {"code": exc.code, "message": str(exc)},
                )
                admin_store.update_usage(
                    payload.generation_id,
                    "error",
                    usage_totals["input"],
                    usage_totals["output"],
                )
            except Exception:
                logger.exception("Unexpected AI streaming failure.")
                yield format_sse(
                    "error",
                    {"code": "provider_error", "message": "The AI provider returned an error."},
                )
                admin_store.update_usage(
                    payload.generation_id,
                    "error",
                    usage_totals["input"],
                    usage_totals["output"],
                )
            finally:
                await generations.finish(payload.generation_id)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.post("/api/auth/login", response_model=TokenResponse)
    async def login(
        payload: LoginRequest,
        response: Response,
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        try:
            return auth.login(payload.user_id, payload.password.get_secret_value())
        except InvalidCredentialsError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid user ID or password.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    @app.post("/api/auth/refresh", response_model=TokenResponse)
    async def refresh(
        payload: RefreshRequest,
        response: Response,
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        try:
            return auth.refresh(payload.refresh_token.get_secret_value())
        except InvalidCredentialsError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired refresh token.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    @app.post("/api/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
    async def logout(
        identity: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> Response:
        user, session_id = identity
        try:
            auth.logout(user, session_id)
        except InvalidCredentialsError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/api/auth/me", response_model=UserResponse)
    async def me(
        identity: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
        response: Response,
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return auth.public_user(identity[0])

    @app.get("/api/admin/users", response_model=list[UserResponse])
    async def list_users(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        response: Response,
    ) -> list[dict]:
        response.headers["Cache-Control"] = "no-store"
        auth: AuthService = request.app.state.auth
        store: JsonUserStore = request.app.state.store
        return [auth.public_user(user) for user in store.list_users()]

    @app.post(
        "/api/admin/users",
        response_model=UserResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_user(
        payload: CreateUserRequest,
        identity: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        response: Response,
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        try:
            user = auth.create_user(
                payload.user_id,
                payload.password.get_secret_value(),
                payload.role,
            )
        except DuplicateUserError:
            append_audit(request, identity[0], "user_create", result="failure", detail="duplicate user")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A user with this ID already exists.",
            ) from None
        append_audit(request, identity[0], "user_create", target=user)
        return auth.public_user(user)

    @app.patch("/api/admin/users/status", response_model=UserResponse)
    async def set_user_status(
        payload: UserStatusRequest,
        identity: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        response: Response,
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store: JsonUserStore = request.app.state.store
        auth: AuthService = request.app.state.auth
        try:
            user = store.set_user_active(payload.user_id, payload.is_active)
        except UserNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found.",
            ) from None
        except LastActiveAdminError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The last active admin cannot be disabled.",
            ) from None
        append_audit(
            request,
            identity[0],
            "user_deactivate" if not payload.is_active else "user_activate",
            target=user,
        )
        return auth.public_user(user)

    @app.patch("/api/admin/users", response_model=UserResponse)
    async def edit_user(
        payload: EditUserRequest,
        identity: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        response: Response,
        auth: Annotated[AuthService, Depends(get_auth)],
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store: JsonUserStore = request.app.state.store
        password_hash = (
            auth.hash_password(payload.password.get_secret_value())
            if payload.password is not None
            else None
        )
        try:
            user = store.update_user(
                payload.user_id,
                role=payload.role,
                is_active=payload.is_active,
                password_hash=password_hash,
            )
        except UserNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.") from None
        except LastActiveAdminError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The last active admin access cannot be removed.",
            ) from None
        action = "user_role_change" if payload.role is not None else "user_modify"
        append_audit(request, identity[0], action, target=user)
        return auth.public_user(user)

    @app.delete("/api/admin/users", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_user(
        payload: DeleteUserRequest,
        identity: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
    ) -> Response:
        store: JsonUserStore = request.app.state.store
        try:
            target = store.find_user_by_id(payload.user_id)
            store.delete_user(payload.user_id)
        except UserNotFoundError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found.",
            ) from None
        except LastActiveAdminError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The last active admin cannot be deleted.",
            ) from None
        if target is not None:
            append_audit(request, identity[0], "user_delete", target=target)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    def filtered_usage_records(
        request: Request,
        date_from: str | None,
        date_to: str | None,
    ) -> list:
        admin_store: JsonAdminStore = request.app.state.admin_store
        records = admin_store.list_usage()
        start = None
        end = None
        try:
            if date_from:
                start = datetime.fromisoformat(date_from.replace("Z", "+00:00"))
            if date_to:
                end = datetime.fromisoformat(date_to.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid date range.",
            )
        if start is not None and start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end is not None and end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        return [
            record for record in records
            if (start is None or record.created_at >= start)
            and (end is None or record.created_at <= end)
        ]

    def estimated_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
        model = next((item for item in AVAILABLE_MODELS if item.id == model_id), None)
        if model is None:
            return 0.0
        cost = (
            input_tokens * model.input_usd_per_million / 1_000_000
            + output_tokens * model.output_usd_per_million / 1_000_000
        )
        return round(cost, 8)

    @app.get("/api/admin/usage/summary")
    async def usage_summary(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict:
        records = filtered_usage_records(request, date_from, date_to)
        input_tokens = sum(record.input_tokens for record in records)
        output_tokens = sum(record.output_tokens for record in records)
        cost = sum(
            estimated_cost(record.model, record.input_tokens, record.output_tokens)
            for record in records
        )
        return {
            "requests": len(records),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "estimated_cost_usd": round(cost, 8),
        }

    @app.get("/api/admin/usage/by-model")
    async def usage_by_model(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        records = filtered_usage_records(request, date_from, date_to)
        result: dict[str, dict] = {}
        for record in records:
            item = result.setdefault(record.model, {
                "model": record.model,
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            })
            item["requests"] += 1
            item["input_tokens"] += record.input_tokens
            item["output_tokens"] += record.output_tokens
            item["total_tokens"] += record.input_tokens + record.output_tokens
            item["estimated_cost_usd"] += estimated_cost(
                record.model,
                record.input_tokens,
                record.output_tokens,
            )
        for item in result.values():
            item["estimated_cost_usd"] = round(item["estimated_cost_usd"], 8)
        return list(result.values())

    @app.get("/api/admin/usage/by-user")
    async def usage_by_user(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        records = filtered_usage_records(request, date_from, date_to)
        store: JsonUserStore = request.app.state.store
        result: dict[str, dict] = {}
        for record in records:
            item = result.setdefault(record.user_lookup_hash, {
                "user_id": "Unknown",
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            })
            user = next(
                (
                    candidate for candidate in store.list_users()
                    if candidate.user_id_lookup_hash == record.user_lookup_hash
                ),
                None,
            )
            if user is not None:
                item["user_id"] = store.decrypt_user_id(user)
            item["requests"] += 1
            item["input_tokens"] += record.input_tokens
            item["output_tokens"] += record.output_tokens
            item["total_tokens"] += record.input_tokens + record.output_tokens
            item["estimated_cost_usd"] += estimated_cost(
                record.model,
                record.input_tokens,
                record.output_tokens,
            )
        for item in result.values():
            item["estimated_cost_usd"] = round(item["estimated_cost_usd"], 8)
        return list(result.values())

    @app.get("/api/admin/audit")
    async def audit_log(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        if not 1 <= limit <= 100:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Limit must be 1-100.")
        if offset < 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Offset cannot be negative.")
        admin_store: JsonAdminStore = request.app.state.admin_store
        store: JsonUserStore = request.app.state.store
        records = admin_store.list_audit()[offset:offset + limit]
        lookup = {
            user.user_id_lookup_hash: store.decrypt_user_id(user)
            for user in store.list_users()
        }
        return [
            {
                "timestamp": record.timestamp,
                "administrator_user_id": lookup.get(record.administrator_lookup_hash, "Unknown"),
                "action": record.action,
                "target_user_id": record.target_user_id,
                "result": record.result,
                "detail": record.detail,
            }
            for record in records
        ]

    @app.get("/api/admin/usage/daily")
    async def daily_usage(
        _: Annotated[tuple[StoredUser, str], Depends(require_admin)],
        request: Request,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        records = filtered_usage_records(request, date_from, date_to)
        result: dict[str, dict] = {}
        for record in records:
            day = record.created_at.astimezone(timezone.utc).date().isoformat()
            item = result.setdefault(day, {
                "date": day,
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            })
            item["requests"] += 1
            item["input_tokens"] += record.input_tokens
            item["output_tokens"] += record.output_tokens
            item["total_tokens"] += record.input_tokens + record.output_tokens
            item["estimated_cost_usd"] += estimated_cost(
                record.model,
                record.input_tokens,
                record.output_tokens,
            )
        for item in result.values():
            item["estimated_cost_usd"] = round(item["estimated_cost_usd"], 8)
        return [result[key] for key in sorted(result)]

    @app.get("/api/usage/me")
    async def own_usage(
        identity: Annotated[tuple[StoredUser, str], Depends(get_current_user)],
        request: Request,
    ) -> dict:
        records = [
            record for record in request.app.state.admin_store.list_usage()
            if record.user_lookup_hash == identity[0].user_id_lookup_hash
        ]
        input_tokens = sum(record.input_tokens for record in records)
        output_tokens = sum(record.output_tokens for record in records)
        cost = sum(
            estimated_cost(record.model, record.input_tokens, record.output_tokens)
            for record in records
        )
        return {
            "requests": len(records),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "estimated_cost_usd": round(cost, 8),
        }

    return app


app = create_app()
