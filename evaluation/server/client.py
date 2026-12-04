# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

from __future__ import annotations

import logging
import inspect
import time
from typing import Optional

import websockets.sync.client

from . import msgpack_numpy


class WebsocketClientPolicy:
    """Call a remote policy served by :class:`WebsocketPolicyServer`."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = 10093,
        api_key: Optional[str] = None,
        server_wait_timeout: float = 3600,
    ) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server(timeout=server_wait_timeout)

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def _wait_for_server(self, timeout: float) -> tuple[websockets.sync.client.ClientConnection, dict]:
        logging.info("Waiting for server at %s...", self._uri)
        deadline = time.monotonic() + timeout
        # websockets >= 15 discovers proxies by default. Disable that for this
        # direct simulator connection without changing the process environment.
        options = {"proxy": None} if "proxy" in inspect.signature(websockets.sync.client.connect).parameters else {}

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Failed to connect to server within {timeout} seconds")
            try:
                headers = (
                    {"Authorization": f"Api-Key {self._api_key}"}
                    if self._api_key
                    else None
                )
                connection = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    open_timeout=min(10, remaining),
                    **options,
                )
                try:
                    metadata = msgpack_numpy.unpackb(connection.recv(timeout=min(10, remaining)))
                except Exception:
                    connection.close()
                    raise
                return connection, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server %s...", self._uri)
                time.sleep(2)

    def ping(self) -> dict:
        self._ws.send(self._packer.pack({"type": "ping"}))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Server error (ping):\n{response}")
        return msgpack_numpy.unpackb(response)

    def infer(self, observation: dict) -> dict:
        self._ws.send(self._packer.pack({"payload": observation, "type": "infer"}))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def close(self) -> None:
        self._ws.close()
