import hashlib
from importlib.metadata import version
from pathlib import Path

import truss_server
from _truss_common import errors
from fastapi import HTTPException
from starlette.responses import JSONResponse, PlainTextResponse


class Model:
    def predict(self, request: dict):
        if request["case"] == "runtime":
            return {
                "server": hashlib.sha256(
                    Path(truss_server.__file__).read_bytes()
                ).hexdigest(),
                "errors": hashlib.sha256(
                    Path(errors.__file__).read_bytes()
                ).hexdigest(),
                "codec": version("starlette-native-compression"),
            }
        if request["case"] == "native":
            raise HTTPException(status_code=400, detail="fixture error")
        if request["case"] == "json":
            return JSONResponse({"detail": "fixture error"}, status_code=400)
        return PlainTextResponse("fixture error", status_code=400)
