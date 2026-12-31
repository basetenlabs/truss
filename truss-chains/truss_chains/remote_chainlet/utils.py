import asyncio
import builtins
import collections
import contextlib
import contextvars
import functools
import json
import logging
import os
import sys
import textwrap
import threading
import time
import traceback
import typing
from collections.abc import AsyncIterator
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Iterator,
    Mapping,
    NoReturn,
    Optional,
    Type,
    TypeVar,
    Union,
)

import httpx
import pydantic

from truss.templates.shared import dynamic_config_resolver
from truss_chains import private_types, public_types, utils

if TYPE_CHECKING:
    import aiohttp
    import fastapi

try:
    import prometheus_client
except ImportError:
    logging.warning("Optional `prometheus_client` is not installed.")

    class _NoOpMetric:
        def labels(self, *args: object, **kwargs: object) -> "_NoOpMetric":
            return self

        def inc(self, amount: float = 1.0) -> None:
            pass

        def dec(self, amount: float = 1.0) -> None:
            pass

        def set(self, value: float) -> None:
            pass

        def observe(self, value: float) -> None:
            pass

    class prometheus_client:  # type: ignore[no-redef]
        def Gauge(*args, **kwargs) -> _NoOpMetric:
            return _NoOpMetric()

        def Counter(*args, **kwargs) -> _NoOpMetric:
            return _NoOpMetric()


try:
    from fastapi import WebSocketDisconnect
except ImportError:
    # NB(nikhil): Stub implementation of WebSocketDisconnect, in case local environment doesn't have
    # fastapi.
    class WebSocketDisconnect(Exception):  # type: ignore[no-redef]
        def __init__(self, code: int, reason: Optional[str] = None):
            super().__init__()
            self.code = code
            self.reason = reason


try:
    from starlette.websockets import WebSocketState
except ImportError:
    # NB(nikhil): Stub implementation of WebSocketState, in case local environment doesn't have starlette.
    class WebSocketState:  # type: ignore[no-redef]
        CONNECTED = "connected"


T = TypeVar("T")

_LockT = TypeVar("_LockT", bound=Union[threading.Lock, asyncio.Lock])
_SemaphoreT = TypeVar(
    "_SemaphoreT", bound=Union[threading.Semaphore, asyncio.Semaphore]
)


_ONGOING_REQUESTS = prometheus_client.Gauge(
    name="dependency_chainlet_ongoing_requests",
    documentation="Number of ongoing (executing) requests to dependency Chainlet.",
    labelnames=["dependency_chainlet"],
)

_QUEUED_REQUESTS = prometheus_client.Gauge(
    name="dependency_chainlet_queued_requests",
    documentation="Number of queued (waiting) requests  to dependency Chainlet.",
    labelnames=["dependency_chainlet"],
)
_TOTAL_REQUESTS = prometheus_client.Gauge(
    name="dependency_chainlet_total_requests",
    documentation="Total number of requests (ongoing + queued)  to dependency Chainlet.",
    labelnames=["dependency_chainlet"],
)
_REQUESTS_TOTAL = prometheus_client.Counter(
    name="dependency_chainlet_requests_total",
    documentation="Total number of requests  to dependency Chainlet.",
    labelnames=["dependency_chainlet"],
)


@functools.lru_cache(maxsize=1)
def load_dynamic_chainlet_config() -> dict[str, public_types.ServiceDescriptorUrls]:
    """Load and validate ``dynamic_chainlet_config`` (display name → URLs).

    Result is LRU-cached per process; tests that patch mount paths must call
    ``cache_clear()`` on this function first.

    Raises ``MissingDependencyError`` if unset or empty.
    """
    dynamic_chainlet_config_str = dynamic_config_resolver.get_dynamic_config_value_sync(
        private_types.DYNAMIC_CHAINLET_CONFIG_KEY
    )
    if not dynamic_chainlet_config_str:
        raise public_types.MissingDependencyError(
            f"No '{private_types.DYNAMIC_CHAINLET_CONFIG_KEY}' "
            "found. Cannot override Chainlet configs."
        )
    data = json.loads(dynamic_chainlet_config_str)
    if not isinstance(data, dict):
        # Ignore unexpected root types (e.g. `json.dumps("")` decodes to a string).
        # Historically `in`/`not in` on those values behaved like an empty mapping.
        data = {}
    return {
        name: public_types.ServiceDescriptorUrls.model_validate(entry)
        for name, entry in data.items()
    }


def populate_chainlet_service_predict_urls(
    chainlet_to_service: Mapping[str, private_types.ServiceDescriptor],
) -> Mapping[str, public_types.DeployedServiceDescriptor]:
    """Combine static ``ServiceDescriptor`` entries (from codegen / ``config.yaml``) with
    predict and internal URLs from the mounted ``dynamic_chainlet_config``.
    """
    if not chainlet_to_service:
        return {}

    dynamic_chainlet_config = load_dynamic_chainlet_config()

    chainlet_to_deployed_service: dict[str, public_types.DeployedServiceDescriptor] = {}
    for chainlet_name, service_descriptor in chainlet_to_service.items():
        display_name = service_descriptor.display_name

        # NOTE: The Chainlet `display_name` in the Truss CLI
        # corresponds to Chainlet `name` in the backend. As
        # the dynamic Chainlet config is keyed on the backend
        # Chainlet name, we have to look up config values by
        # using the `display_name` in the service descriptor.
        if display_name not in dynamic_chainlet_config:
            raise public_types.MissingDependencyError(
                f"Chainlet '{display_name}' not found in "
                f"'{private_types.DYNAMIC_CHAINLET_CONFIG_KEY}'. "
                f"Dynamic Chainlet config keys: {list(dynamic_chainlet_config)}."
            )

        url: dict[str, Any]
        if internal_url := dynamic_chainlet_config[display_name].internal_url:
            url = {"internal_url": internal_url}
        else:
            predict_url = dynamic_chainlet_config[display_name].predict_url
            url = {"predict_url": predict_url}

        chainlet_to_deployed_service[chainlet_name] = (
            public_types.DeployedServiceDescriptor(
                display_name=display_name,
                name=service_descriptor.name,
                options=service_descriptor.options,
                **url,
            )
        )

    return chainlet_to_deployed_service


class _BaseSemaphoreWrapper(Generic[_LockT, _SemaphoreT]):
    """Add logging and metrics to semaphore."""

    _lock: _LockT
    _semaphore: _SemaphoreT

    _concurrency_limit: int
    _dependency_chainlet_name: str
    _log_interval_sec: float
    _last_log_time: float
    _pending_count: int
    _wait_times: collections.deque[float]

    def __init__(
        self,
        concurrency_limit: int,
        dependency_chainlet_name: str,
        log_interval_sec: float = 300.0,
    ) -> None:
        self._concurrency_limit = concurrency_limit
        self._dependency_chainlet_name = dependency_chainlet_name
        self._log_interval_sec = log_interval_sec
        self._last_log_time = time.time()
        self._pending_count = 0
        self._wait_times = collections.deque(maxlen=1000)

    @property
    def ongoing_requests(self) -> int:
        return self._concurrency_limit - self._semaphore._value

    @property
    def queued_requests(self) -> int:
        return self._pending_count

    def _maybe_log_stats(self, ongoing_requests: int, queued_requests: int) -> None:
        now = time.time()
        if now - self._last_log_time < self._log_interval_sec:
            return

        self._last_log_time = now

        if not self._wait_times:
            logging.debug(
                f"[{self._dependency_chainlet_name}] no recent requests to log."
            )
            return

        wait_list = list(self._wait_times)
        p50: float
        p90: float
        used_nytro = False
        if len(wait_list) >= 384 and os.environ.get("TRUSS_DISABLE_NYTRO") != "1":
            try:
                from nytro.stdlib.stats import percentiles_f64

                # statistics.quantiles uses exclusive positions; translate p90 to
                # Nytro's inclusive interpolation so the logged value is unchanged.
                p90_quantile = (0.9 * (len(wait_list) + 1) - 1) / (len(wait_list) - 1)
                res = percentiles_f64(wait_list, [0.5, p90_quantile])
                p50, p90 = float(res[0]), float(res[1])
                used_nytro = True
            except ImportError:
                used_nytro = False
        if not used_nytro:
            wait_list.sort()
            n = len(wait_list)
            mid = n // 2
            p50 = wait_list[mid] if n % 2 else (wait_list[mid - 1] + wait_list[mid]) / 2
            if n < 10:
                p90 = wait_list[-1]
            else:
                # Match statistics.quantiles(n=10, method="exclusive")[8].
                k, r = divmod(9 * (n + 1), 10)
                p90 = (wait_list[k - 1] * (10 - r) + wait_list[k] * r) / 10

        if p50 >= 0.001 or p90 >= 0.001:
            num_waiting = sum(1 for t in wait_list if t > 0.001)
            logging.warning(
                f"Queueing calls to `{self._dependency_chainlet_name}` Chainlet. "
                f"Momentarily there are {ongoing_requests} ongoing requests and "
                f"{queued_requests} waiting requests.\n"
                f"Wait stats: p50={p50:.3f}s, p90={p90:.3f}s.\n"
                f"Of the last {len(wait_list)} requests, {num_waiting} had to wait. "
                f"In many uses cases queueing is fine and does not give a net latency "
                "increase, because the dependency Chainlet replicas cannot process "
                "bursts of requests instantly anyway. Redesigning you algorithm to "
                "send requests more evenly spaced over time could be beneficial and "
                "remove this warning. Alternatively, you could increase "
                f"`concurrency_limit` (currently {self._concurrency_limit}) for "
                f"the {self._dependency_chainlet_name} dependency, but might "
                "risk failures due to overload."
            )
        else:
            logging.debug(
                f"No queueing of calls to `{self._dependency_chainlet_name}`."
            )


class AsyncSemaphoreWrapper(_BaseSemaphoreWrapper[asyncio.Lock, asyncio.Semaphore]):
    def __init__(
        self,
        concurrency_limit: int,
        dependency_chainlet_name: str,
        log_interval_sec: float = 300.0,
    ) -> None:
        super().__init__(concurrency_limit, dependency_chainlet_name, log_interval_sec)
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(concurrency_limit)

    @contextlib.asynccontextmanager
    async def __call__(self) -> AsyncIterator[None]:
        _REQUESTS_TOTAL.labels(dependency_chainlet=self._dependency_chainlet_name).inc()
        _QUEUED_REQUESTS.labels(
            dependency_chainlet=self._dependency_chainlet_name
        ).inc()
        _TOTAL_REQUESTS.labels(dependency_chainlet=self._dependency_chainlet_name).inc()

        start_time = time.perf_counter()

        async with self._lock:
            self._pending_count += 1

        async with self._semaphore:
            wait_duration = time.perf_counter() - start_time
            _QUEUED_REQUESTS.labels(
                dependency_chainlet=self._dependency_chainlet_name
            ).dec()
            _ONGOING_REQUESTS.labels(
                dependency_chainlet=self._dependency_chainlet_name
            ).inc()

            async with self._lock:
                self._pending_count -= 1
                self._wait_times.append(wait_duration)
                self._maybe_log_stats(
                    ongoing_requests=self.ongoing_requests,
                    queued_requests=self.queued_requests,
                )

            try:
                yield
            finally:
                _ONGOING_REQUESTS.labels(
                    dependency_chainlet=self._dependency_chainlet_name
                ).dec()
                _TOTAL_REQUESTS.labels(
                    dependency_chainlet=self._dependency_chainlet_name
                ).dec()


class ThreadSemaphoreWrapper(
    _BaseSemaphoreWrapper[threading.Lock, threading.Semaphore]
):
    def __init__(
        self,
        concurrency_limit: int,
        dependency_chainlet_name: str,
        log_interval_sec: float = 300.0,
    ) -> None:
        super().__init__(concurrency_limit, dependency_chainlet_name, log_interval_sec)
        self._lock = threading.Lock()
        self._semaphore = threading.Semaphore(concurrency_limit)

    @contextlib.contextmanager
    def __call__(self) -> Iterator[None]:
        _REQUESTS_TOTAL.labels(dependency_chainlet=self._dependency_chainlet_name).inc()
        _QUEUED_REQUESTS.labels(
            dependency_chainlet=self._dependency_chainlet_name
        ).inc()
        _TOTAL_REQUESTS.labels(dependency_chainlet=self._dependency_chainlet_name).inc()

        start_time = time.perf_counter()

        with self._lock:
            self._pending_count += 1

        with self._semaphore:
            wait_duration = time.perf_counter() - start_time
            _QUEUED_REQUESTS.labels(
                dependency_chainlet=self._dependency_chainlet_name
            ).dec()
            _ONGOING_REQUESTS.labels(
                dependency_chainlet=self._dependency_chainlet_name
            ).inc()

            with self._lock:
                self._pending_count -= 1
                self._wait_times.append(wait_duration)
                self._maybe_log_stats(
                    ongoing_requests=self.ongoing_requests,
                    queued_requests=self.queued_requests,
                )

            try:
                yield
            finally:
                _ONGOING_REQUESTS.labels(
                    dependency_chainlet=self._dependency_chainlet_name
                ).dec()
                _TOTAL_REQUESTS.labels(
                    dependency_chainlet=self._dependency_chainlet_name
                ).dec()


_trace_parent_context: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "trace_parent", default=None
)
_request_id_context: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "request_id", default=None
)
_chain_request_id_context: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar("chain_request_id", default=None)
)


@contextlib.contextmanager
def _trace_parent(headers: Mapping[str, str]) -> Iterator[None]:
    token = _trace_parent_context.set(
        headers.get(private_types.OTEL_TRACE_PARENT_HEADER_KEY, "")
    )
    try:
        yield
    finally:
        _trace_parent_context.reset(token)


@contextlib.contextmanager
def trace_parent_raw(trace_parent: str) -> Iterator[None]:
    token = _trace_parent_context.set(trace_parent)
    try:
        yield
    finally:
        _trace_parent_context.reset(token)


def get_trace_parent() -> Optional[str]:
    return _trace_parent_context.get()


@contextlib.contextmanager
def _request_id(headers: Mapping[str, str]) -> Iterator[None]:
    token = _request_id_context.set(headers.get(private_types.REQUEST_ID_HEADER_KEY))
    try:
        yield
    finally:
        _request_id_context.reset(token)


def get_request_id() -> Optional[str]:
    return _request_id_context.get()


@contextlib.contextmanager
def _chain_request_id(headers: Mapping[str, str]) -> Iterator[None]:
    token = _chain_request_id_context.set(
        headers.get(private_types.CHAIN_REQUEST_ID_HEADER_KEY)
    )
    try:
        yield
    finally:
        _chain_request_id_context.reset(token)


def get_chain_request_id() -> Optional[str]:
    return _chain_request_id_context.get()


def pydantic_set_field_dict(obj: pydantic.BaseModel) -> dict[str, pydantic.BaseModel]:
    """Like `BaseModel.model_dump(exclude_unset=True), but only top-level.

    This is used to get kwargs for invoking a function, while dropping fields for which
    there is no value explicitly set in the pydantic model. A field is considered unset
    if the key was not present in the incoming JSON request (from which the model was
    parsed/initialized) and the pydantic model has a default value, such as `None`.

    By dropping these unset fields, the default values from the function definition
    will be used instead. This behavior ensures correct handling of arguments where
    the function has a default, such as in the case of `run_remote`. If the model has
    an optional field defaulting to `None`, this approach differentiates between
    the user explicitly passing a value of `None` and the field being unset in the
    request.

    """
    return {name: getattr(obj, name) for name in obj.model_fields_set}


# Error Propagation Utils. #############################################################


def _handle_exception(exception: Exception) -> NoReturn:
    """Raises `HTTPException` with `RemoteErrorDetail`."""
    try:
        import fastapi
    except ImportError:
        raise utils.make_optional_import_error("fastapi")

    if hasattr(exception, "__module__"):
        exception_module_name = exception.__module__
    else:
        exception_module_name = None

    error_stack = traceback.extract_tb(exception.__traceback__)
    # Filter everything before (model.py) and after (stubs, error handling) so that only
    # user-defined code remains. See test_e2e.py::test_chain for expected results.
    model_predict_index = 0
    first_stub_index = len(error_stack)
    for i, frame in enumerate(error_stack):
        if frame.filename.endswith("model/model.py") and frame.name == "predict":
            model_predict_index = i + 1
        if frame.filename.endswith("remote_chainlet/stub.py") and frame.name.startswith(
            "predict"  # predict sync|async|stream.
        ):
            first_stub_index = i - 1
            break

    final_tb = error_stack[model_predict_index:first_stub_index]
    stack = [
        public_types.RemoteErrorDetail.StackFrame.from_frame_summary(frame)
        for frame in final_tb
    ]
    error = public_types.RemoteErrorDetail(
        exception_cls_name=exception.__class__.__name__,
        exception_module_name=exception_module_name,
        exception_message=str(exception),
        user_stack_trace=list(stack),
    )
    if isinstance(exception, fastapi.HTTPException):
        status_code = exception.status_code
    else:
        status_code = fastapi.status.HTTP_500_INTERNAL_SERVER_ERROR

    raise fastapi.HTTPException(
        status_code=status_code, detail=error.model_dump()
    ) from exception


def _resolve_exception_class(error: public_types.RemoteErrorDetail) -> Type[Exception]:
    """Tries to find the exception class in builtins or imported libs,
    falls back to `public_types.GenericRemoteError` if not found."""
    exception_cls = None
    if error.exception_module_name is None:
        exception_cls = getattr(builtins, error.exception_cls_name, None)
    else:
        if mod := sys.modules.get(error.exception_module_name):
            exception_cls = getattr(mod, error.exception_cls_name, None)

    if exception_cls is None:
        logging.warning(
            f"Could not resolve exception with name `{error.exception_cls_name}` "
            f"and module `{error.exception_module_name}` - fall back to "
            f"`{public_types.GenericRemoteException.__name__}`."
        )
        exception_cls = public_types.GenericRemoteException

    if issubclass(exception_cls, pydantic.ValidationError):
        # Cannot re-raise naively.
        # https://github.com/pydantic/pydantic/issues/6734.
        exception_cls = public_types.GenericRemoteException

    return exception_cls


def _handle_response_error(response_json: dict, base_msg: str, http_status: int):
    try:
        import fastapi
    except ImportError:
        raise utils.make_optional_import_error("fastapi")

    try:
        error_json = response_json["error"]
    except KeyError as e:
        logging.error(f"response_json: {response_json}")
        raise ValueError(
            f"{base_msg}. Could not get `error` field from JSON response."
        ) from e

    try:
        error = public_types.RemoteErrorDetail.model_validate(error_json)
    except pydantic.ValidationError as e:
        if isinstance(error_json, str):
            msg = f"{base_msg}: '{error_json}'"
            raise public_types.GenericRemoteException(msg) from None
        raise ValueError(
            f"{base_msg}: Could not parse chainlet error. Error details are expected "
            "to be either a plain string (old truss models) or a serialized "
            f"`{public_types.RemoteErrorDetail.__name__}`, got:\n{repr(error_json)}"
        ) from e

    exception_cls = _resolve_exception_class(error)
    error_format = textwrap.indent(error.format(), "│   ")
    *lines, last_line = error_format.splitlines()
    last_line = f"╰{last_line[1:]}" if last_line.startswith("│") else last_line
    error_format = "\n".join(lines + [last_line])
    msg = (
        f"(showing chained remote errors, root error at the bottom)\n"
        f"├─ {base_msg}\n"
        f"{error_format}"
    )

    if issubclass(exception_cls, fastapi.HTTPException):
        raise fastapi.HTTPException(status_code=http_status, detail=msg)

    try:
        exc = exception_cls(msg)
    except Exception:  # ruff
        # Some exceptions cannot be directly instantiated with message, fallback.
        exc = public_types.GenericRemoteException(msg)

    raise exc


def _make_base_error_message(remote_name: str, http_status: int) -> str:
    return (
        f"Error calling dependency Chainlet `{remote_name}`, "
        f"HTTP status={http_status}, trace ID=`{get_trace_parent()}`."
    )


def response_raise_errors(response: httpx.Response, remote_name: str) -> None:
    """In case of error, raise it.

    If the response error contains `RemoteErrorDetail`, it tries to re-raise
    the same exception that was raised remotely and falls back to
    `GenericRemoteException` if the exception class could not be resolved.

    Exception messages are chained to trace back to the root cause, i.e. the first
    Chainlet that raised an exception. E.g. the message might look like this:

    ```
    Chainlet-Traceback (most recent call last):
      File "/packages/itest_chain.py", line 132, in run_remote
        value = self._accumulate_parts(text_parts.parts)
      File "/packages/itest_chain.py", line 144, in _accumulate_parts
        value += self._text_to_num.run_remote(part)
    ValueError: (showing chained remote errors, root error at the bottom)
    ├─ Error in dependency Chainlet `TextToNum` (HTTP status 500):
    │   Chainlet-Traceback (most recent call last):
    │     File "/packages/itest_chain.py", line 87, in run_remote
    │       generated_text = self._replicator.run_remote(data)
    │   ValueError: (showing chained remote errors, root error at the bottom)
    │   ├─ Error in dependency Chainlet `TextReplicator` (HTTP status 500):
    │   │   Chainlet-Traceback (most recent call last):
    │   │     File "/packages/itest_chain.py", line 52, in run_remote
    │   │       validate_data(data)
    │   │     File "/packages/itest_chain.py", line 36, in validate_data
    │   │       raise ValueError(f"This input is too long: {len(data)}.")
    ╰   ╰   ValueError: This input is too long: 100.
    ```
    """
    if response.is_error:
        base_msg = _make_base_error_message(remote_name, response.status_code)
        try:
            response_json = response.json()
        except Exception as e:
            raise ValueError(base_msg) from e
        _handle_response_error(response_json, base_msg, response.status_code)


async def async_response_raise_errors(
    response: "aiohttp.ClientResponse", remote_name: str
) -> None:
    """Async version of `async_response_raise_errors`."""
    if response.status >= 400:
        base_msg = _make_base_error_message(remote_name, response.status)
        try:
            response_json = await response.json()
        except Exception as e:
            raise ValueError(base_msg) from e
        _handle_response_error(response_json, base_msg, response.status)


@contextlib.contextmanager
def predict_context(headers: Mapping[str, str]) -> Iterator[None]:
    with _trace_parent(headers), _request_id(headers), _chain_request_id(headers):
        try:
            yield
        except Exception as e:
            _handle_exception(e)


class WebsocketWrapperFastAPI:
    """Implements `private_types.WebSocketProtocol` around fastAPI object."""

    # TODO: consider if we want to wrap/translate exceptions thrown as well. Currently
    #  this is somewhat loopy, as `fastapi.WebSocketDisconnect` just passes through,
    #  but we have not documented either, so it's not directly a contradiction.

    def __init__(self, websocket: "fastapi.WebSocket") -> None:
        self._websocket = websocket
        self.headers: Mapping[str, str] = websocket.headers

    async def close(self, code: int = 1000, reason: Optional[str] = None) -> None:
        await self._websocket.close(code=code, reason=reason)

    async def receive(self) -> Union[str, bytes]:
        message = await self._websocket.receive()

        if message.get("type") == "websocket.disconnect":
            # NB(nikhil): Mimics FastAPI `_raise_on_disconnect`, since otherwise the user has no
            # way of detecting that the client disconnected.
            raise WebSocketDisconnect(message["code"], message.get("reason"))
        elif message.get("text"):
            return typing.cast(str, message["text"])
        else:
            return typing.cast(bytes, message["bytes"])

    async def receive_text(self) -> str:
        return await self._websocket.receive_text()

    async def receive_bytes(self) -> bytes:
        return await self._websocket.receive_bytes()

    async def receive_json(self) -> Any:
        return await self._websocket.receive_json()

    async def send_text(self, data: str) -> None:
        await self._websocket.send_text(data)

    async def send_bytes(self, data: bytes) -> None:
        await self._websocket.send_bytes(data)

    async def send_json(self, data: Any) -> None:
        await self._websocket.send_json(data)

    async def iter_text(self) -> AsyncIterator[str]:
        return self._websocket.iter_text()

    async def iter_bytes(self) -> AsyncIterator[bytes]:
        return self._websocket.iter_bytes()

    async def iter_json(self) -> AsyncIterator[Any]:
        return self._websocket.iter_json()

    async def is_connected(self) -> bool:
        # NB(nikhil): This isn't a foolproof mechanism for detecting whether a websocket
        # connection is actually alive, ping/pong messages are best suited for that. However,
        # as a heuristic to determine if a message is safe to send, this can do a pretty good job.
        return (
            self._websocket.application_state == WebSocketState.CONNECTED
            and self._websocket.client_state == WebSocketState.CONNECTED
        )
