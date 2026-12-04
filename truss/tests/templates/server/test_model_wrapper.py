import asyncio
import importlib
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import opentelemetry.sdk.trace as sdk_trace
import pytest
import yaml
from starlette.requests import Request
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def connected_request():
    mock_request = MagicMock(spec=Request)
    mock_request.is_disconnected = AsyncMock(return_value=False)
    return mock_request


@pytest.fixture
def app_path(truss_container_fs: Path, helpers: Any):
    truss_container_app_path = truss_container_fs / "app"
    model_file_content = """
class Model:
    def __init__(self):
        self.load_count = 0

    def load(self):
        self.load_count += 1
        if self.load_count <= 2:
            raise RuntimeError('Simulated error')

    def predict(self, request):
        return request
    """
    with (
        helpers.file_content(
            truss_container_app_path / "model" / "model.py", model_file_content
        ),
        helpers.sys_path(truss_container_app_path),
    ):
        yield truss_container_app_path


@pytest.mark.anyio
async def test_model_wrapper_load_error_once(app_path, connected_request):
    if "model_wrapper" in sys.modules:
        model_wrapper_module = sys.modules["model_wrapper"]
        importlib.reload(model_wrapper_module)
    else:
        model_wrapper_module = importlib.import_module("model_wrapper")
    model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    os.chdir(app_path)
    model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
    model_wrapper.load()
    # Allow load thread to execute
    time.sleep(1)
    output = await model_wrapper.predict({}, connected_request)
    assert output == {}
    assert model_wrapper._model.load_count == 2


def test_load_completion_is_logged_before_readiness(app_path):
    model_wrapper_module = importlib.import_module("model_wrapper")
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    model_wrapper = model_wrapper_module.ModelWrapper(config, sdk_trace.NoOpTracer())
    readiness_at_completion = []

    def observe_log(message):
        if message.startswith("Completed model.load()"):
            readiness_at_completion.append(model_wrapper.ready)

    with (
        patch.object(model_wrapper, "_load_impl"),
        patch.object(model_wrapper._logger, "info", side_effect=observe_log),
    ):
        model_wrapper.load()

    assert readiness_at_completion == [False]
    assert model_wrapper.ready


def test_model_wrapper_load_error_more_than_allowed(app_path, helpers):
    with helpers.env_var("NUM_LOAD_RETRIES_TRUSS", "0"):
        if "model_wrapper" in sys.modules:
            model_wrapper_module = sys.modules["model_wrapper"]
            importlib.reload(model_wrapper_module)
        else:
            model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())
        os.chdir(app_path)
        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
        model_wrapper.load()
        # Allow load thread to execute
        time.sleep(1)
        assert model_wrapper.load_failed


@pytest.mark.anyio
@pytest.mark.integration
async def test_model_wrapper_streaming_timeout(app_path):
    if "model_wrapper" in sys.modules:
        model_wrapper_module = sys.modules["model_wrapper"]
        importlib.reload(model_wrapper_module)
    else:
        model_wrapper_module = importlib.import_module("model_wrapper")
    model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")

    # Create an instance of ModelWrapper with streaming_read_timeout set to 5 seconds
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    config["runtime"]["streaming_read_timeout"] = 5
    model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
    model_wrapper.load()
    assert model_wrapper._config.get("runtime").get("streaming_read_timeout") == 5


@pytest.mark.anyio
async def test_gather_generator_decodes_byte_chunks(app_path):
    if "model_wrapper" in sys.modules:
        model_wrapper_module = sys.modules["model_wrapper"]
        importlib.reload(model_wrapper_module)
    else:
        model_wrapper_module = importlib.import_module("model_wrapper")
    gather_generator = getattr(model_wrapper_module, "_gather_generator")

    async def byte_stream():
        # A 4-byte emoji split across the chunk boundary must survive.
        yield b"hello \xf0\x9f"
        yield b"\x98\x80"

    assert await gather_generator(byte_stream()) == "hello \U0001f600"


@pytest.mark.anyio
async def test_stream_discards_output_after_consumer_exits(app_path):
    model_wrapper_module = importlib.import_module("model_wrapper")
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    tracer = sdk_trace.NoOpTracer()
    model_wrapper = model_wrapper_module.ModelWrapper(config, tracer)

    resume = asyncio.Event()
    cleaned_up = asyncio.Event()
    produced = []

    async def stream():
        produced.append(0)
        yield b"0"
        # Hold production until after the consumer is gone.
        await resume.wait()
        for i in range(1, 10):
            produced.append(i)
            yield str(i).encode()

    with patch.object(
        model_wrapper,
        "_write_response_to_queue",
        wraps=model_wrapper._write_response_to_queue,
    ) as write_spy:
        consumer = await model_wrapper._stream_with_background_task(
            stream(), tracer.start_span("test"), None, cleanup_fn=cleaned_up.set
        )
        assert await consumer.__anext__() == b"0"
        # Simulates the client disconnecting after the first chunk.
        await consumer.aclose()

        resume.set()
        await asyncio.wait_for(cleaned_up.wait(), timeout=5)

    # The generator still runs to completion, but nothing is left buffered
    # except the end-of-stream sentinel.
    assert produced == list(range(10))
    response_queue = write_spy.call_args.args[0]
    assert response_queue.qsize() == 1
    assert response_queue.get_nowait() == model_wrapper_module.SENTINEL


@pytest.mark.anyio
async def test_stream_discards_output_when_consumer_dropped_before_first_read(app_path):
    model_wrapper_module = importlib.import_module("model_wrapper")
    config = yaml.safe_load((app_path / "config.yaml").read_text())
    tracer = sdk_trace.NoOpTracer()
    model_wrapper = model_wrapper_module.ModelWrapper(config, tracer)

    resume = asyncio.Event()
    cleaned_up = asyncio.Event()
    produced = []

    async def stream():
        # Hold production until after the consumer is gone.
        await resume.wait()
        for i in range(10):
            produced.append(i)
            yield str(i).encode()

    with patch.object(
        model_wrapper,
        "_write_response_to_queue",
        wraps=model_wrapper._write_response_to_queue,
    ) as write_spy:
        consumer = await model_wrapper._stream_with_background_task(
            stream(), tracer.start_span("test"), None, cleanup_fn=cleaned_up.set
        )
        # Simulates the response being dropped before it is ever iterated.
        del consumer

        resume.set()
        await asyncio.wait_for(cleaned_up.wait(), timeout=5)

    # The generator still runs to completion, but nothing is left buffered
    # except the end-of-stream sentinel.
    assert produced == list(range(10))
    response_queue = write_spy.call_args.args[0]
    assert response_queue.qsize() == 1
    assert response_queue.get_nowait() == model_wrapper_module.SENTINEL


@pytest.mark.anyio
async def test_trt_llm_truss_predict(
    trt_llm_truss_container_fs, helpers, connected_request
):
    app_path = trt_llm_truss_container_fs / "app"
    packages_path = trt_llm_truss_container_fs / "packages"
    with (
        _clear_model_load_modules(),
        helpers.sys_paths(app_path, packages_path),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())

        expected_predict_response = "test"
        mock_predict_called = False

        async def mock_predict(return_value, request):
            nonlocal mock_predict_called
            mock_predict_called = True
            return expected_predict_response

        mock_engine = Mock(predict=mock_predict)
        mock_extension = Mock()
        mock_extension.load = Mock()
        mock_extension.model_args = Mock(return_value={"engine": mock_engine})
        with patch.object(
            model_wrapper_module, "_init_extension", return_value=mock_extension
        ):
            model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
            model_wrapper.load()
            resp = await model_wrapper.predict({}, connected_request)
            mock_extension.load.assert_called()
            mock_extension.model_args.assert_called()
            assert mock_predict_called
            assert resp == expected_predict_response


@pytest.mark.asyncio
async def test_trt_llm_truss_missing_model_py(
    trt_llm_truss_container_fs, helpers, connected_request
):
    app_path = trt_llm_truss_container_fs / "app"
    (app_path / "model" / "model.py").unlink()

    packages_path = trt_llm_truss_container_fs / "packages"
    with (
        _clear_model_load_modules(),
        helpers.sys_paths(app_path, packages_path),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())

        expected_predict_response = "test"
        mock_predict_called = False

        # Need to import from the same path as ModelWrapper for retries to work.
        errors_module = sys.modules["_truss_common.errors"]

        # NB(nikhil): The underlying .load() takes longer on CI, so we wrap predict until the model is ready.
        @retry(
            retry=retry_if_exception_type(errors_module.ModelNotReady),
            stop=stop_after_attempt(2),
            wait=wait_fixed(0.5),
        )
        async def predict_with_retry(model_wrapper):
            return await model_wrapper.predict({}, connected_request)

        async def mock_predict(return_value, request: Request):
            nonlocal mock_predict_called
            mock_predict_called = True
            return expected_predict_response

        mock_engine = Mock(predict=mock_predict, spec=["predict"])
        mock_extension = Mock()
        mock_extension.load = Mock()
        mock_extension.model_override = Mock(return_value=mock_engine)
        with patch.object(
            model_wrapper_module, "_init_extension", return_value=mock_extension
        ):
            model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
            model_wrapper.load()
            resp = await predict_with_retry(model_wrapper)
            mock_extension.load.assert_called()
            mock_extension.model_override.assert_called()
            assert mock_predict_called
            assert resp == expected_predict_response


@pytest.mark.anyio
async def test_open_ai_completion_endpoints(
    open_ai_container_fs, helpers, connected_request
):
    app_path = open_ai_container_fs / "app"
    with (
        _clear_model_load_modules(),
        helpers.sys_paths(app_path),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())

        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
        model_wrapper.load()

        predict_resp = await model_wrapper.predict({}, connected_request)
        assert predict_resp == "predict"

        completions_resp = await model_wrapper.completions({}, connected_request)
        assert completions_resp == "completions"

        chat_completions_resp = await model_wrapper.chat_completions(
            {}, connected_request
        )
        assert chat_completions_resp == "chat_completions"

        embeddings_resp = await model_wrapper.embeddings({}, connected_request)
        assert embeddings_resp == "embeddings"


@pytest.mark.anyio
async def test_messages_endpoint(open_ai_container_fs, helpers, connected_request):
    app_path = open_ai_container_fs / "app"
    with (
        _clear_model_load_modules(),
        helpers.sys_paths(app_path),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())

        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
        model_wrapper.load()

        messages_resp = await model_wrapper.messages({}, connected_request)
        assert messages_resp == "messages"

        responses_resp = await model_wrapper.responses({}, connected_request)
        assert responses_resp == "responses"


@pytest.fixture
def generic_pydantic_app_path(truss_container_fs: Path, helpers: Any):
    truss_container_app_path = truss_container_fs / "app"
    # Parameterizing a generic pydantic model at module scope makes pydantic look
    # up `sys.modules[<model module name>]` while model.py is being executed.
    model_file_content = """
from typing import Generic, TypeVar

import pydantic
from typing_extensions import TypeAlias

T = TypeVar("T")


class Options(pydantic.BaseModel):
    value: int


class Request(pydantic.BaseModel, Generic[T]):
    options: T


Alias: TypeAlias = Request[Options]


class Model:
    def predict(self, request: Alias) -> int:
        return request.options.value
    """
    with (
        helpers.file_content(
            truss_container_app_path / "model" / "model.py", model_file_content
        ),
        helpers.sys_path(truss_container_app_path),
    ):
        yield truss_container_app_path


@pytest.fixture
def failing_import_app_path(truss_container_fs: Path, helpers: Any):
    truss_container_app_path = truss_container_fs / "app"
    model_file_content = """
raise RuntimeError("Simulated import error")
    """
    with (
        helpers.file_content(
            truss_container_app_path / "model" / "model.py", model_file_content
        ),
        helpers.sys_path(truss_container_app_path),
    ):
        yield truss_container_app_path


def test_model_module_registered_in_sys_modules(generic_pydantic_app_path):
    with _clear_model_load_modules(), _change_directory(generic_pydantic_app_path):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((generic_pydantic_app_path / "config.yaml").read_text())
        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
        model_wrapper._load_impl()

        assert "model.model" in sys.modules
        assert sys.modules["model.model"].Model is type(model_wrapper._model)
        assert not hasattr(sys.modules["model.model"], "__path__")


@pytest.fixture
def package_import_app_path(truss_container_fs: Path, helpers: Any):
    truss_container_app_path = truss_container_fs / "app"
    helper_path = truss_container_app_path / "model" / "helper.py"
    helper_path.write_text('TOKEN = "pkg"\n')
    model_file_content = """
from model.helper import TOKEN


class Model:
    def predict(self, request):
        return TOKEN
    """
    try:
        with (
            helpers.file_content(
                truss_container_app_path / "model" / "model.py", model_file_content
            ),
            helpers.sys_path(truss_container_app_path),
        ):
            yield truss_container_app_path
    finally:
        helper_path.unlink(missing_ok=True)


def test_model_package_import_during_load(package_import_app_path):
    with _clear_model_load_modules(), _change_directory(package_import_app_path):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((package_import_app_path / "config.yaml").read_text())
        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())
        model_wrapper._load_impl()

        assert model_wrapper._model.predict(None) == "pkg"
        assert hasattr(sys.modules["model"], "__path__")
    sys.modules.pop("model.helper", None)


def test_failed_model_load_leaves_no_sys_modules_entry(failing_import_app_path):
    with _clear_model_load_modules(), _change_directory(failing_import_app_path):
        model_wrapper_module = importlib.import_module("model_wrapper")
        model_wrapper_class = getattr(model_wrapper_module, "ModelWrapper")
        config = yaml.safe_load((failing_import_app_path / "config.yaml").read_text())
        model_wrapper = model_wrapper_class(config, sdk_trace.NoOpTracer())

        with pytest.raises(RuntimeError, match="Simulated import error"):
            model_wrapper._load_impl()

        assert "model.model" not in sys.modules


_STRING_ANNOTATIONS_HEADER = """
from __future__ import annotations

import fastapi
import pydantic


class Input(pydantic.BaseModel):
    value: int


class Output(pydantic.BaseModel):
    value: int
"""


@pytest.mark.parametrize(
    "model_class,expected_arg_config,expected_input,expected_output",
    [
        (
            """
class Model:
    def predict(self, request: fastapi.Request):
        return "ok"
""",
            "REQUEST_ONLY",
            None,
            None,
        ),
        (
            """
class Model:
    def predict(self, inputs: Input, request: fastapi.Request) -> Output:
        return Output(value=inputs.value)
""",
            "INPUTS_AND_REQUEST",
            "Input",
            "Output",
        ),
        (
            """
class Model:
    def predict(self, inputs: Input) -> Output:
        return Output(value=inputs.value)
""",
            "INPUTS_ONLY",
            "Input",
            "Output",
        ),
        (
            """
class Model:
    def preprocess(self, inputs: Input) -> dict:
        return inputs.model_dump()

    def predict(self, inputs: dict) -> dict:
        return inputs

    def postprocess(self, result: dict) -> Output:
        return Output(**result)
""",
            "INPUTS_ONLY",
            "Input",
            "Output",
        ),
    ],
    ids=["request_only", "inputs_and_request", "inputs_only", "pre_and_postprocess"],
)
def test_string_annotations_are_resolved(
    truss_container_fs,
    helpers,
    model_class,
    expected_arg_config,
    expected_input,
    expected_output,
):
    app_path = truss_container_fs / "app"
    with (
        helpers.file_content(
            app_path / "model" / "model.py", _STRING_ANNOTATIONS_HEADER + model_class
        ),
        helpers.sys_paths(app_path),
        _clear_model_load_modules(),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())
        model_wrapper = model_wrapper_module.ModelWrapper(
            config, sdk_trace.NoOpTracer()
        )
        model_wrapper.load()

        assert model_wrapper.ready
        descriptor = model_wrapper.model_descriptor
        assert descriptor.predict.arg_config.name == expected_arg_config
        assert model_wrapper.skip_input_parsing == (
            expected_arg_config == "REQUEST_ONLY"
        )
        schema = descriptor.truss_schema
        if expected_input is None:
            assert schema is None
        else:
            assert schema.input_type.__name__ == expected_input
            assert schema.output_type.__name__ == expected_output


def test_unresolvable_string_annotations_keep_loading(truss_container_fs, helpers):
    app_path = truss_container_fs / "app"
    model_code = """
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from not_installed import Input


class Model:
    def predict(self, inputs: Input):
        return inputs
"""
    with (
        helpers.file_content(app_path / "model" / "model.py", model_code),
        helpers.sys_paths(app_path),
        _clear_model_load_modules(),
        _change_directory(app_path),
    ):
        model_wrapper_module = importlib.import_module("model_wrapper")
        config = yaml.safe_load((app_path / "config.yaml").read_text())
        model_wrapper = model_wrapper_module.ModelWrapper(
            config, sdk_trace.NoOpTracer()
        )
        model_wrapper.load()

        assert model_wrapper.ready
        descriptor = model_wrapper.model_descriptor
        assert descriptor.predict.arg_config.name == "INPUTS_ONLY"
        assert descriptor.truss_schema is None


@contextmanager
def _change_directory(new_directory: Path):
    original_directory = os.getcwd()
    os.chdir(str(new_directory))
    try:
        yield
    finally:
        os.chdir(original_directory)


@contextmanager
def _clear_model_load_modules():
    """Clear dangling references to model and model_wrapper modules

    We do this before to clear any debris from before, and after to clean up
    after self. This is meant for cases where we simulate running a truss model
    in process, where these modules are loaded dyamically.
    """
    # These are left over by TrussModuleLoader used by local prediction tests.
    # TODO(pankaj) Find a way for TrussModuleLoader to clean up after itself.
    _remove_model_load_sys_modules()
    yield
    _remove_model_load_sys_modules()


def _remove_model_load_sys_modules():
    if "model" in sys.modules:
        del sys.modules["model"]
    if "model.model" in sys.modules:
        del sys.modules["model.model"]
    if "model_wrapper" in sys.modules:
        del sys.modules["model_wrapper"]
