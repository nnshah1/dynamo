# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request metrics and the configured deadline on the robot-policy route.

A frontend started with ``--action-deadline-ms`` serves a standalone WebSocket
policy that answers one observation quickly and the next one late. The client
states no deadline, as robot clients do not, so the frontend's own applies.
"""

import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.robot.openpi_parity.wire import pack
from tests.utils.managed_process import DynamoFrontendProcess

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.gpu_0]

# Wide enough that a prompt reply through a loaded CI host still meets it.
DEADLINE_MS = 500


def _samples(text: str, name: str) -> dict[str, float]:
    """Samples of one metric, keyed by their label text."""
    found = {}
    for line in text.splitlines():
        if line.startswith(name + "{"):
            labels, value = line[len(name) :].rsplit(" ", 1)
            found[labels] = float(value)
    return found


def _one(samples: dict[str, float], *label_parts: str) -> float:
    matches = [v for k, v in samples.items() if all(p in k for p in label_parts)]
    assert len(matches) == 1, (label_parts, samples)
    return matches[0]


@pytest.mark.asyncio
async def test_observations_are_requests_counted_against_the_deadline(
    request, tmp_path, monkeypatch
):
    metadata = pack({"action_dim": 2})
    reply = pack({"actions": [[1.0, 0.0]]})

    async def policy(req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await ws.send_bytes(metadata)
        async for message in ws:
            if message.data == b"slow":
                await asyncio.sleep(2 * DEADLINE_MS / 1e3)
            await ws.send_bytes(reply)
        return ws

    app = web.Application()
    app.router.add_get("/policy", policy)
    monkeypatch.delenv("NATS_SERVER", raising=False)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as client:
        frontend = DynamoFrontendProcess(
            request,
            frontend_port=0,
            extra_env={"DYN_FILE_KV": str(tmp_path)},
            extra_args=[
                "--discovery-backend",
                "file",
                "--event-plane",
                "zmq",
                "--request-plane",
                "tcp",
                "--model-name",
                "arm",
                "--openpi-engine-url",
                str(upstream.make_url("/policy").with_scheme("ws")),
                "--action-deadline-ms",
                str(DEADLINE_MS),
            ],
        )
        base = f"http://127.0.0.1:{frontend.http_port}"
        frontend.health_check_urls.append(f"{base}/health")
        route = f"{base}/v1/realtime/robot/openpi"
        with frontend:
            async with asyncio.timeout(20):
                async with client.ws_connect(route) as robot:
                    assert await robot.receive_bytes() == metadata
                    await robot.send_bytes(b"fast")
                    assert await robot.receive_bytes() == reply
                    await robot.send_bytes(b"slow")
                    assert await robot.receive_bytes() == reply

                # A client that states its own deadline overrides the frontend's.
                async with client.ws_connect(route + "?deadline_ms=5000") as robot:
                    await robot.receive_bytes()
                    await robot.send_bytes(b"slow")
                    assert await robot.receive_bytes() == reply

                async with client.get(f"{base}/metrics") as response:
                    text = await response.text()

    deadline = _samples(text, "dynamo_frontend_request_deadline_total")
    assert _one(deadline, 'endpoint="actions"', 'model="arm"', 'deadline="met"') == 2
    assert _one(deadline, 'endpoint="actions"', 'model="arm"', 'deadline="missed"') == 1

    # The handshake is not a request; each observation is.
    requests_total = _samples(text, "dynamo_frontend_requests_total")
    assert (
        _one(requests_total, 'endpoint="actions"', 'model="arm"', 'status="success"')
        == 3
    )
    assert _one(_samples(text, "dynamo_frontend_inflight_requests"), 'model="arm"') == 0
