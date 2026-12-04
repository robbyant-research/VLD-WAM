# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""Policy serving and its CLI; model dependencies load only when serving."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import socket
import sys
import traceback


def to_pil_preserve(images, scale_float: bool = True):
    """Convert nested image arrays to PIL images without changing their layout."""
    import numpy as np
    from PIL import Image

    def convert(value):
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, tuple):
            return tuple(convert(item) for item in value)
        if isinstance(value, Image.Image):
            return value
        if not isinstance(value, np.ndarray):
            raise TypeError(f"Unsupported element type: {type(value)}")
        if value.ndim != 3:
            raise ValueError(f"Expected 3D array (H, W, C), got shape={value.shape}")
        if value.shape[2] not in (1, 3, 4):
            raise ValueError(f"Channel count must be 1/3/4, got {value.shape[2]}")

        array = value
        if np.issubdtype(array.dtype, np.floating):
            if not scale_float:
                raise TypeError("Float array provided but scale_float=False")
            array = (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif array.dtype != np.uint8:
            array = array.astype(np.uint8)

        if array.shape[2] == 1:
            return Image.fromarray(array[:, :, 0], mode="L")
        return Image.fromarray(array, mode="RGB" if array.shape[2] == 3 else "RGBA")

    return convert(images)


class WebsocketPolicyServer:
    """Serve policy ping and inference requests over WebSocket."""

    def __init__(
        self,
        policy,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        import websockets.asyncio.server

        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket):
        import websockets.frames

        from . import msgpack_numpy

        logging.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                response = self._route_message(msg)
                await websocket.send(packer.pack(response))
            except websockets.ConnectionClosed:
                logging.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    def _route_message(self, msg: dict) -> dict:
        """Route a ping or inference request and return a structured response."""
        req_id = msg.get("request_id", "default")
        message_type = msg.get("type", "infer")
        payload = msg.get("payload", msg)

        if message_type == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}

        if message_type == "infer":
            if not isinstance(payload, dict):
                return {
                    "status": "error",
                    "ok": False,
                    "type": "inference_result",
                    "request_id": req_id,
                    "error": {"message": "Payload must be a dict", "payload_type": str(type(payload))},
                }
            try:
                payload["batch_images"] = to_pil_preserve(payload["batch_images"])
                output = self._policy.predict_action(**payload)
            except Exception as error:
                logging.exception("Policy inference error (request_id=%s)", req_id)
                return {
                    "status": "error",
                    "ok": False,
                    "type": "inference_result",
                    "request_id": req_id,
                    "error": {"message": str(error)},
                }
            return {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "request_id": req_id,
                "data": output,
            }

        return {
            "status": "error",
            "ok": False,
            "type": "unknown",
            "request_id": req_id,
            "error": {"message": f"Unsupported message type '{message_type}'"},
        }


def main(args) -> None:
    import torch

    from model.base import VLDWAMBase
    from evaluation.server.metadata import checkpoint_identity

    identity = checkpoint_identity(args.ckpt_path)

    vla = VLDWAMBase.from_pretrained(args.ckpt_path, config_path_replacements=args.path_map)

    device = torch.device(f"cuda:{args.cuda}")

    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to(device).eval()
    if checkpoint_identity(args.ckpt_path) != identity:
        raise RuntimeError("Checkpoint or sidecars changed while the server was loading")

    hostname = socket.gethostname()
    logging.info("Creating server on %s at %s:%s", hostname, args.host, args.port)

    server = WebsocketPolicyServer(
        policy=vla,
        host=args.host,
        port=args.port,
        metadata={"checkpoint_identity": identity},
    )
    logging.info("server running ...")
    server.serve_forever()


def forward_log(path, prefix):
    """Append each prefixed stdin line in one write for concurrent server logs."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        prefix = prefix.encode()
        for line in sys.stdin.buffer:
            os.write(fd, prefix + line.rstrip(b"\n") + b"\n")
    finally:
        os.close(fd)


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", help="Local .pt checkpoint, with its run sidecars")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--forward-log", metavar="PATH", help="Prefix stdin into a shared log without loading a model.")
    parser.add_argument("--log-prefix", default="")
    parser.add_argument(
        "--path-map",
        type=json.loads,
        default=None,
        help='JSON mapping for relocated checkpoint paths, e.g. {"/old/weights":"/new/weights"}',
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = build_argparser()
    args = parser.parse_args()
    if args.forward_log:
        forward_log(args.forward_log, args.log_prefix)
    else:
        if not args.ckpt_path:
            parser.error("--ckpt_path is required unless --forward-log is used")
        if args.path_map is not None and (
            not isinstance(args.path_map, dict)
            or any(
                not isinstance(k, str) or not k or not isinstance(v, str)
                for k, v in args.path_map.items()
            )
        ):
            parser.error("--path-map must map nonempty source strings to destination strings")
        main(args)
