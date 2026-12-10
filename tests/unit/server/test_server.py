import asyncio
import base64
import datetime
import hashlib
from importlib.metadata import version as distribution_version
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit


import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from requests import ConnectionError, HTTPError, Response
from starlette.requests import ClientDisconnect

import krkn_ai.server as server_module
from krkn_ai.models.app import CommandRunResult, FitnessResult
from krkn_ai.models.scenario.base import ScenarioOrigin
from krkn_ai.models.scenario.scenario_dummy import DummyScenario
from krkn_ai.run_results import parse_run_artifacts
from krkn_ai.server import (
    ArtifactStore,
    CommitRequest,
    _request_with_retry,
    _upload_files,
    create_app,
    upload_results,
)
from krkn_ai.utils.fs import read_config_from_file

TOKEN_HEADERS = {"Authorization": "Bearer service-token"}


def _track_delete_lock_attempt(monkeypatch, attempted: threading.Event, name: str):
    original_flock = server_module.fcntl.flock
    original_delete = ArtifactStore.delete

    def tracked_flock(descriptor, operation):
        if (
            threading.current_thread().name == name
            and operation & server_module.fcntl.LOCK_EX
        ):
            attempted.set()
        return original_flock(descriptor, operation)

    def tracked_delete(store, uid):
        current_thread = threading.current_thread()
        previous_name = current_thread.name
        current_thread.name = name
        try:
            return original_delete(store, uid)
        finally:
            current_thread.name = previous_name

    monkeypatch.setattr(server_module.fcntl, "flock", tracked_flock)
    monkeypatch.setattr(ArtifactStore, "delete", tracked_delete)


@pytest.mark.parametrize(
    "origin",
    ["initial", "crossover", "composition", "parameter_mutation", "type_mutation"],
)
def test_legacy_scenario_origin_tag_is_normalized_safely(origin: str):
    path = "yaml/generation_0/scenario_7.yaml"
    content = f"""\
generation_id: 0
scenario_id: 7
scenario:
  name: pod_scenarios
  origin: !!python/object/apply:krkn_ai.models.scenario.base.ScenarioOrigin
    - {origin}
fitness_result:
  fitness_score: 10
""".encode()
    checksum = hashlib.sha256(content).hexdigest()
    with pytest.raises(HTTPException) as error:
        parse_run_artifacts({path: (content, checksum)})
    assert error.value.status_code == 503

    progress = json.dumps(
        {
            "resultChecksums": {"0:7": checksum},
            "fitnessFinalByScenario": {"0:7": False},
        }
    ).encode()
    parsed = parse_run_artifacts(
        {
            path: (content, checksum),
            "progress.json": (progress, hashlib.sha256(progress).hexdigest()),
        }
    )
    assert parsed.scenarios["0:7"].value["scenario"]["origin"] == origin

    arbitrary_tag = content.replace(
        b"python/object/apply:krkn_ai.models.scenario.base.ScenarioOrigin",
        b"python/object/apply:os.system",
    )
    with pytest.raises(HTTPException) as error:
        parse_run_artifacts(
            {path: (arbitrary_tag, hashlib.sha256(arbitrary_tag).hexdigest())}
        )
    assert error.value.status_code == 502

    invalid_value = content.replace(origin.encode(), b"not-an-origin")
    with pytest.raises(HTTPException) as error:
        parse_run_artifacts(
            {path: (invalid_value, hashlib.sha256(invalid_value).hexdigest())}
        )
    assert error.value.status_code == 502


@pytest.mark.parametrize(
    ("finality", "expected_status"),
    [({"0:7": 1}, 502), ({"0:8": True}, 503)],
)
def test_invalid_fitness_finality_is_rejected(
    finality: dict[str, object], expected_status: int
):
    result_path = "json/generation_0/custom-name.json"
    result = json.dumps(
        {
            "generation_id": 0,
            "scenario_id": 7,
            "scenario": {"name": "pod_scenarios"},
            "fitness_result": {},
        }
    ).encode()
    checksum = hashlib.sha256(result).hexdigest()
    progress = json.dumps(
        {
            "fitnessFinalByScenario": finality,
            "resultChecksums": {"0:7": checksum},
        }
    ).encode()

    with pytest.raises(HTTPException) as error:
        parse_run_artifacts(
            {
                result_path: (result, checksum),
                "progress.json": (progress, hashlib.sha256(progress).hexdigest()),
            }
        )
    assert error.value.status_code == expected_status


def test_invalid_scenario_outcome_is_rejected_during_snapshot_validation():
    result_path = "json/generation_0/scenario-7.json"
    result = json.dumps(
        {
            "generation_id": 0,
            "scenario_id": 7,
            "scenario": {"name": "pod_scenarios"},
            "outcome": "interrupted",
            "fitness_result": {},
        }
    ).encode()
    checksum = hashlib.sha256(result).hexdigest()

    with pytest.raises(HTTPException) as error:
        parse_run_artifacts({result_path: (result, checksum)})
    assert error.value.status_code == 502


def test_service_version_returns_installed_distribution_version(
    tmp_path: Path, monkeypatch
):
    client = TestClient(create_app(tmp_path, "service-token"))

    def unexpected_lock(*args, **kwargs):
        raise AssertionError("version endpoint must not acquire artifact locks")

    monkeypatch.setattr(server_module.fcntl, "flock", unexpected_lock)
    response = client.get("/v1/version", headers=TOKEN_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"version": distribution_version("krkn_ai")}


@pytest.mark.parametrize(
    "headers",
    [None, {"Authorization": "Bearer wrong-token"}],
)
def test_service_version_requires_authentication(tmp_path: Path, headers):
    client = TestClient(create_app(tmp_path, "service-token"))

    response = client.get("/v1/version", headers=headers)

    assert response.status_code == 401


def test_private_image_requirements_endpoint_returns_canonical_catalog(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))

    response = client.get("/v1/images/requirements", headers=TOKEN_HEADERS)

    assert response.status_code == 200
    assert response.json()["scenarioTags"]
    assert response.json()["workloadImageTags"] == {
        "hog": "workload-krkn-hog",
        "tools": "workload-krkn-tools",
        "synFlood": "workload-krkn-syn-flood",
        "networkChaos": "workload-krkn-network-chaos",
    }
    assert client.get("/v1/images/requirements").status_code == 401


def test_discovery_threads_private_inventory_without_putting_it_in_config(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    inventory = {
        "registryName": "managed",
        "repository": "registry.example.test/krkn/scenarios",
        "availableTags": ["pod-scenarios"],
        "workloadImageTags": {"hog": "workload-krkn-hog"},
        "orchestratorImage": "registry.example.test/krkn/ai@sha256:" + "a" * 64,
        "resultUploaderImage": "registry.example.test/krkn/uploader@sha256:" + "b" * 64,
    }
    with patch(
        "krkn_ai.server.discover_config",
        return_value="scenario:\n  pod_scenarios:\n    enable: true\n",
    ) as discover:
        response = client.post(
            "/v1/discoveries",
            headers=TOKEN_HEADERS,
            json={
                "kubeconfig": base64.b64encode(b"apiVersion: v1\n").decode(),
                "registryName": "managed",
                "imageInventory": inventory,
            },
        )

    assert response.status_code == 200
    assert "managed" not in response.json()["configYaml"]
    context = discover.call_args.kwargs["registry_context"]
    assert context.registry_name == "managed"


def test_discovery_rejects_inventory_registry_name_mismatch(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    response = client.post(
        "/v1/discoveries",
        headers=TOKEN_HEADERS,
        json={
            "kubeconfig": base64.b64encode(b"apiVersion: v1\n").decode(),
            "registryName": "selected",
            "imageInventory": {
                "registryName": "other",
                "repository": "registry.example.test/krkn/scenarios",
                "availableTags": [],
                "workloadImageTags": {},
                "orchestratorImage": "registry.example.test/krkn/ai@sha256:" + "a" * 64,
                "resultUploaderImage": "registry.example.test/krkn/uploader@sha256:"
                + "b" * 64,
            },
        },
    )

    assert response.status_code == 422


def test_discovery_renders_runner_kubeconfig(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    with patch(
        "krkn_ai.server.discover_config",
        return_value="kubeconfig_file_path: /input/kubeconfig\n",
    ) as discover:
        response = client.post(
            "/v1/discoveries",
            headers=TOKEN_HEADERS,
            json={"kubeconfig": base64.b64encode(b"apiVersion: v1\n").decode()},
        )
    assert response.status_code == 200
    assert response.json() == {
        "configYaml": "kubeconfig_file_path: /input/kubeconfig\n",
        "warnings": [],
    }
    assert discover.call_args.kwargs["rendered_kubeconfig"] == "/input/kubeconfig"


def test_discovery_preserves_results_when_prometheus_is_unavailable(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))

    def discover_config(*args, warnings, **kwargs):
        warnings.append("Prometheus unavailable")
        return "cluster_components:\n  namespaces: []\n"

    with patch("krkn_ai.server.discover_config", side_effect=discover_config):
        response = client.post(
            "/v1/discoveries",
            headers=TOKEN_HEADERS,
            json={"kubeconfig": base64.b64encode(b"apiVersion: v1\n").decode()},
        )

    assert response.status_code == 200
    assert response.json() == {
        "configYaml": "cluster_components:\n  namespaces: []\n",
        "warnings": ["Prometheus unavailable"],
    }


def test_artifacts_become_visible_with_in_progress_manifest(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    payload = b"run result"
    digest = hashlib.sha256(payload).hexdigest()
    upload = client.put(
        "/v1/runs/run-1/files/nested/result.txt",
        headers={**TOKEN_HEADERS, "X-Checksum-Sha256": digest},
        content=payload,
    )
    assert upload.status_code == 201
    assert (
        client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).status_code == 404
    )
    in_progress = {
        "status": "in_progress",
        "files": [
            {"path": "nested/result.txt", "sha256": digest, "size": len(payload)}
        ],
    }
    assert (
        client.post(
            "/v1/runs/run-1/commit", headers=TOKEN_HEADERS, json=in_progress
        ).status_code
        == 200
    )
    committed = client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).json()
    assert {key: committed[key] for key in in_progress} == in_progress
    assert isinstance(committed["committedAt"], str)
    assert (
        client.get(
            "/v1/runs/run-1/files/nested/result.txt", headers=TOKEN_HEADERS
        ).content
        == payload
    )
    updated_payload = b"updated result"
    updated_digest = hashlib.sha256(updated_payload).hexdigest()
    assert (
        client.put(
            "/v1/runs/run-1/files/nested/result.txt",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": updated_digest},
            content=updated_payload,
        ).status_code
        == 201
    )
    updated_in_progress = {
        "status": "in_progress",
        "files": [
            {
                "path": "nested/result.txt",
                "sha256": updated_digest,
                "size": len(updated_payload),
            }
        ],
    }
    assert (
        client.post(
            "/v1/runs/run-1/commit",
            headers=TOKEN_HEADERS,
            json=updated_in_progress,
        ).status_code
        == 200
    )
    committed = client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).json()
    assert {key: committed[key] for key in updated_in_progress} == updated_in_progress
    assert isinstance(committed["committedAt"], str)
    completed = {**updated_in_progress, "status": "succeeded"}
    assert (
        client.post(
            "/v1/runs/run-1/commit", headers=TOKEN_HEADERS, json=completed
        ).status_code
        == 200
    )
    committed = client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).json()
    assert {key: committed[key] for key in completed} == completed
    assert isinstance(committed["committedAt"], str)


def test_checksum_and_path_traversal_are_rejected(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    assert (
        client.put(
            "/v1/runs/run-1/files/result.txt",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": "0" * 64},
            content=b"different",
        ).status_code
        == 422
    )
    assert (
        client.put(
            "/v1/runs/run-1/files/%2E%2E/secret.txt",
            headers={
                **TOKEN_HEADERS,
                "X-Checksum-Sha256": hashlib.sha256(b"x").hexdigest(),
            },
            content=b"x",
        ).status_code
        == 422
    )
    assert (
        client.put(
            "/v1/runs/%2E%2E/files/secret.txt",
            headers={
                **TOKEN_HEADERS,
                "X-Checksum-Sha256": hashlib.sha256(b"x").hexdigest(),
            },
            content=b"x",
        ).status_code
        == 422
    )


def test_manifest_commit_is_idempotent(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    payload = b"value"
    digest = hashlib.sha256(payload).hexdigest()
    assert (
        client.put(
            "/v1/runs/run-1/files/result.txt",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": digest},
            content=payload,
        ).status_code
        == 201
    )
    manifest = {
        "status": "succeeded",
        "files": [{"path": "result.txt", "sha256": digest, "size": len(payload)}],
    }
    assert (
        client.post(
            "/v1/runs/run-1/commit", headers=TOKEN_HEADERS, json=manifest
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/runs/run-1/commit", headers=TOKEN_HEADERS, json=manifest
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/runs/run-1/commit",
            headers=TOKEN_HEADERS,
            json={**manifest, "status": "in_progress"},
        ).status_code
        == 409
    )


def test_artifact_upload_enforces_file_and_run_limits(tmp_path: Path):
    client = TestClient(
        create_app(
            tmp_path,
            "service-token",
            max_artifact_bytes=4,
            max_run_bytes=3,
        )
    )
    first = b"two"
    assert (
        client.put(
            "/v1/runs/run-1/files/first.txt",
            headers={
                **TOKEN_HEADERS,
                "X-Checksum-Sha256": hashlib.sha256(first).hexdigest(),
            },
            content=first,
        ).status_code
        == 201
    )

    second = b"two"
    response = client.put(
        "/v1/runs/run-1/files/second.txt",
        headers={
            **TOKEN_HEADERS,
            "X-Checksum-Sha256": hashlib.sha256(second).hexdigest(),
        },
        content=second,
    )

    assert response.status_code == 413


def test_run_limit_counts_retained_revisions_without_double_counting_links(tmp_path):
    client = TestClient(
        create_app(tmp_path, "service-token", max_artifact_bytes=8, max_run_bytes=24)
    )

    def upload(path, content):
        entry = {
            "path": path,
            "sha256": hashlib.sha256(content).hexdigest(),
            "size": len(content),
        }
        response = client.put(
            f"/v1/runs/retained/files/{path}",
            headers={**TOKEN_HEADERS, "X-Checksum-SHA256": entry["sha256"]},
            content=content,
        )
        return entry, response

    stable, response = upload("config.txt", b"constant")
    assert response.status_code == 201
    first, response = upload("run.log", b"firstlog")
    assert response.status_code == 201
    assert (
        client.post(
            "/v1/runs/retained/commit",
            headers=TOKEN_HEADERS,
            json={"status": "in_progress", "files": [stable, first]},
        ).status_code
        == 200
    )

    second, response = upload("run.log", b"next-log")
    assert response.status_code == 201
    assert (
        client.post(
            "/v1/runs/retained/commit",
            headers=TOKEN_HEADERS,
            json={"status": "in_progress", "files": [stable, second]},
        ).status_code
        == 200
    )
    _, response = upload("run.log", b"last-log")
    assert response.status_code == 413
    assert (
        client.get("/v1/runs/retained/files/run.log", headers=TOKEN_HEADERS).content
        == b"next-log"
    )
    assert (
        client.get(
            "/v1/runs/retained/files/run.log",
            headers=TOKEN_HEADERS,
            params={"sha256": first["sha256"]},
        ).content
        == b"firstlog"
    )
    assert (
        client.post(
            "/v1/runs/retained/commit",
            headers=TOKEN_HEADERS,
            json={"status": "failed", "files": [stable, second]},
        ).status_code
        == 200
    )


@pytest.mark.parametrize("run_status", ["failed", "cancelled"])
@pytest.mark.parametrize(
    ("payload", "error_status"),
    [
        (b'{"generation_id":', 502),
        (
            b'{"generation_id":0,"scenario_id":1,"scenario":{},"fitness_result":{}}',
            503,
        ),
    ],
)
def test_terminal_commit_retains_inconsistent_artifacts(
    tmp_path, run_status, payload, error_status
):
    client = TestClient(create_app(tmp_path, "service-token"))
    progress = b'{"resultChecksums":{},"fitnessFinalByScenario":{}}'
    entries = []
    for path, content in [
        ("progress.json", progress),
        ("json/generation_0/scenario.json", payload),
    ]:
        checksum = hashlib.sha256(content).hexdigest()
        assert (
            client.put(
                f"/v1/runs/interrupted/files/{path}",
                headers={**TOKEN_HEADERS, "X-Checksum-SHA256": checksum},
                content=content,
            ).status_code
            == 201
        )
        entries.append({"path": path, "sha256": checksum, "size": len(content)})
        if path == "progress.json":
            assert (
                client.post(
                    "/v1/runs/interrupted/commit",
                    headers=TOKEN_HEADERS,
                    json={"status": "in_progress", "files": entries},
                ).status_code
                == 200
            )
    assert (
        client.post(
            "/v1/runs/interrupted/commit",
            headers=TOKEN_HEADERS,
            json={"status": "in_progress", "files": entries},
        ).status_code
        == error_status
    )
    assert (
        client.get("/v1/runs/interrupted/results", headers=TOKEN_HEADERS).json()[
            "status"
        ]
        == "in_progress"
    )

    response = client.post(
        "/v1/runs/interrupted/commit",
        headers=TOKEN_HEADERS,
        json={"status": run_status, "files": entries},
    )
    assert response.status_code == 200
    assert response.json()["status"] == run_status
    assert (
        client.get(
            "/v1/runs/interrupted/files/json/generation_0/scenario.json",
            headers=TOKEN_HEADERS,
        ).content
        == payload
    )
    assert (
        client.get("/v1/runs/interrupted/summary", headers=TOKEN_HEADERS).status_code
        == error_status
    )


def test_uploader_finalizes_after_malformed_checkpoint(tmp_path, monkeypatch):
    client = TestClient(create_app(tmp_path / "service", "service-token"))
    output = tmp_path / "output"
    run_output = output / "run-1"
    scenario = run_output / "json" / "generation_0" / "scenario.json"
    scenario.parent.mkdir(parents=True)
    scenario.write_bytes(b'{"generation_id":')
    marker = run_output / ".krkn-ai-complete"

    def request(method, url, **kwargs):
        body = kwargs.get("data")
        reply = client.request(
            method,
            urlsplit(url).path,
            headers=kwargs.get("headers"),
            json=kwargs.get("json"),
            content=body.read() if body is not None else None,
        )
        response = Response()
        response.status_code = reply.status_code
        response._content = reply.content
        response.url = url
        return response

    monkeypatch.setenv("KRKNAI_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("KRKNAI_RUN_UID", "run-1")
    monkeypatch.setenv("KRKNAI_SERVICE_URL", "http://service")
    monkeypatch.setenv("KRKNAI_SERVICE_TOKEN", "service-token")
    monkeypatch.setenv("KRKNAI_UPLOAD_INTERVAL_SECONDS", "1")
    monkeypatch.setattr(server_module.requests, "request", request)
    monkeypatch.setattr(server_module, "MAX_REQUEST_ATTEMPTS", 1)
    monkeypatch.setattr(
        server_module.time,
        "sleep",
        lambda _: marker.write_text('{"exitCode":1,"outcome":"failed"}'),
    )

    upload_results()

    assert (
        client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).json()["status"]
        == "failed"
    )
    assert (
        client.get(
            "/v1/runs/run-1/files/json/generation_0/scenario.json",
            headers=TOKEN_HEADERS,
        ).content
        == scenario.read_bytes()
    )


def test_uploader_retries_and_commits_after_failure_marker(tmp_path: Path, monkeypatch):
    output = tmp_path / "output"
    state = tmp_path / "state"
    run_output = output / "run-1"
    run_output.mkdir(parents=True)
    (run_output / ".krkn-ai-complete").write_text('{"exitCode":42}\n')
    (run_output / "result.txt").write_text("result")
    (run_output / ".krkn-ai-tmp-progress.json").write_text("partial")
    (run_output / ".upload-staging").write_text("partial")
    calls = []

    def request(method, url, **kwargs):
        body = kwargs.get("data")
        calls.append((method, url, kwargs, body.read() if body else None))
        if len(calls) == 1:
            raise ConnectionError("temporarily unavailable")

        class Response:
            status_code = 200

            def raise_for_status(self):
                return None

        return Response()

    monkeypatch.setenv("KRKNAI_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(state))
    monkeypatch.setenv("KRKNAI_RUN_UID", "run-1")
    monkeypatch.setenv("KRKNAI_SERVICE_URL", "http://service")
    monkeypatch.setenv("KRKNAI_SERVICE_TOKEN", "token")
    monkeypatch.setattr("krkn_ai.server.requests.request", request)
    monkeypatch.setattr("krkn_ai.server.time.sleep", lambda _: None)
    upload_results()
    assert [method for method, _, _, _ in calls] == ["PUT", "PUT", "POST"]
    assert [call[3] for call in calls[:2]] == [b"result", b"result"]
    assert all(call[1].endswith("/result.txt") for call in calls if call[0] == "PUT")
    assert all(
        call[2]["headers"]["X-Checksum-SHA256"] == hashlib.sha256(call[3]).hexdigest()
        for call in calls[:2]
    )
    assert calls[-1][2]["json"]["files"][0]["path"] == "result.txt"
    assert calls[-1][2]["json"]["status"] == "failed"


def test_uploader_checkpoints_then_finalizes_on_completion(tmp_path: Path, monkeypatch):
    output = tmp_path / "output"
    state = tmp_path / "state"
    run_output = output / "run-1"
    run_output.mkdir(parents=True)
    marker = run_output / ".krkn-ai-complete"
    (run_output / "result.txt").write_text("result")
    calls = []

    def request(method, url, **kwargs):
        body = kwargs.get("data")
        calls.append((method, url, kwargs, body.read() if body else None))

        class Response:
            status_code = 200

            def raise_for_status(self):
                return None

        return Response()

    def complete_run(_: int) -> None:
        marker.write_text('{"exitCode":0}\n')

    monkeypatch.setenv("KRKNAI_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(state))
    monkeypatch.setenv("KRKNAI_RUN_UID", "run-1")
    monkeypatch.setenv("KRKNAI_SERVICE_URL", "http://service")
    monkeypatch.setenv("KRKNAI_SERVICE_TOKEN", "token")
    monkeypatch.setattr("krkn_ai.server.requests.request", request)
    monkeypatch.setattr("krkn_ai.server.time.sleep", complete_run)

    upload_results()

    assert [method for method, _, _, _ in calls] == ["PUT", "POST", "POST"]
    assert [call[2]["json"]["status"] for call in calls[1:]] == [
        "in_progress",
        "succeeded",
    ]


def test_uploader_rescans_checkpoint_after_temporary_validation_mismatch(
    tmp_path: Path, monkeypatch
):
    output = tmp_path / "output"
    state = tmp_path / "state"
    run_output = output / "run-1"
    run_output.mkdir(parents=True)
    marker = run_output / ".krkn-ai-complete"
    progress = run_output / "progress.json"
    scenario = run_output / "scenario.json"
    old_progress = b'{"resultChecksums":{"0:1":"old"}}'
    old_scenario = b'{"generation_id":0,"scenario_id":1}'
    new_progress = b'{"resultChecksums":{"0:1":"new"}}'
    new_scenario = b'{"generation_id":0,"scenario_id":1,"outcome":"cancelled"}'
    progress.write_bytes(old_progress)
    scenario.write_bytes(old_scenario)
    calls = []
    mismatch_sent = False

    class MockResponse:
        def __init__(self, status_code=200, body=None):
            self.status_code = status_code
            self.body = body or {}

        def raise_for_status(self):
            return None

        def json(self):
            return self.body

    def request(method, url, **kwargs):
        nonlocal mismatch_sent
        body = kwargs.get("data")
        uploaded = body.read() if body is not None else None
        calls.append((method, kwargs.get("json"), uploaded))
        if (
            method == "POST"
            and kwargs["json"]["status"] == "in_progress"
            and not mismatch_sent
        ):
            mismatch_sent = True
            progress.write_bytes(new_progress)
            scenario.write_bytes(new_scenario)
            raise HTTPError(response=MockResponse(503, {"detail": "artifact_updating"}))
        return MockResponse()

    def finish_run(_seconds: int) -> None:
        marker.write_text('{"exitCode":143,"outcome":"cancelled"}\n')

    monkeypatch.setenv("KRKNAI_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(state))
    monkeypatch.setenv("KRKNAI_RUN_UID", "run-1")
    monkeypatch.setenv("KRKNAI_SERVICE_URL", "http://service")
    monkeypatch.setenv("KRKNAI_SERVICE_TOKEN", "token")
    monkeypatch.setenv("KRKNAI_UPLOAD_INTERVAL_SECONDS", "1")
    monkeypatch.setattr("krkn_ai.server.requests.request", request)
    monkeypatch.setattr("krkn_ai.server.time.sleep", finish_run)
    monkeypatch.setattr("krkn_ai.server.MAX_REQUEST_ATTEMPTS", 1)

    upload_results()

    commits = [payload for method, payload, _body in calls if method == "POST"]
    assert [payload["status"] for payload in commits] == [
        "in_progress",
        "in_progress",
        "cancelled",
    ]
    expected_new = {
        "progress.json": hashlib.sha256(new_progress).hexdigest(),
        "scenario.json": hashlib.sha256(new_scenario).hexdigest(),
    }
    assert {
        entry["path"]: entry["sha256"] for entry in commits[1]["files"]
    } == expected_new
    assert {
        entry["path"]: entry["sha256"] for entry in commits[2]["files"]
    } == expected_new
    uploaded = {body for method, _payload, body in calls if method == "PUT"}
    assert uploaded == {old_progress, old_scenario, new_progress, new_scenario}


def test_uploader_hashes_the_exact_opened_snapshot(tmp_path: Path, monkeypatch):
    output = tmp_path / "run-1"
    output.mkdir()
    source = output / "result.txt"
    snapshot = b"old committed bytes"
    source.write_bytes(snapshot)
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(tmp_path / "state"))
    uploads = []

    def upload(method, url, **kwargs):
        body = kwargs["data"].read()
        uploads.append((method, url, body, kwargs["headers"]["X-Checksum-SHA256"]))
        source.write_bytes(b"new bytes")

    monkeypatch.setattr("krkn_ai.server._request_with_retry", upload)
    entries = _upload_files(output, "run-1", "http://service", {}, {})

    expected_digest = hashlib.sha256(snapshot).hexdigest()
    assert uploads == [
        (
            "PUT",
            "http://service/v1/runs/run-1/files/result.txt",
            snapshot,
            expected_digest,
        )
    ]
    assert entries[0]["sha256"] == expected_digest
    assert source.read_bytes() == b"new bytes"


def test_request_retry_does_not_retry_client_errors(monkeypatch):
    calls = []
    response = Response()
    response.status_code = 401
    response.url = "http://service"

    def request(*args, **kwargs):
        calls.append((args, kwargs))
        return response

    monkeypatch.setattr("krkn_ai.server.requests.request", request)

    with pytest.raises(HTTPError):
        _request_with_retry("PUT", "http://service")

    assert len(calls) == 1


def test_final_best_scenarios_restore_parameters_by_generation_and_id(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    artifacts = {}
    result_checksums = {}
    for generation in (0, 1):
        path = f"yaml/generation_{generation}/custom-result.yaml"
        content = yaml.safe_dump(
            {
                "generation_id": generation,
                "scenario_id": 7,
                "scenario": {
                    "name": "pod_scenarios",
                    "origin": "initial",
                    "parent_ids": [],
                },
                "fitness_result": {
                    "fitness_score": generation + 10,
                    "scores": [
                        {
                            "id": 1,
                            "fitness_score": generation + 2,
                            "weighted_score": generation + 1,
                            "normalized_score": 0.25,
                        }
                    ],
                },
            }
        ).encode()
        checksum = hashlib.sha256(content).hexdigest()
        artifacts[path] = content
        result_checksums[f"{generation}:7"] = checksum

    progress = json.dumps(
        {
            "resultChecksums": result_checksums,
            "fitnessFinalByScenario": {
                "0:7": True,
                "1:7": True,
            },
        }
    ).encode()
    final_results = json.dumps(
        {
            "best_scenarios": [
                {
                    "generation": 0,
                    "scenario_id": 7,
                    "parameters": {"namespace": "older-generation"},
                },
                {
                    "generation": 1,
                    "scenario_id": 7,
                    "parameters": {"namespace": "newer-generation"},
                },
            ]
        }
    ).encode()
    artifacts["progress.json"] = progress
    artifacts["results.json"] = final_results

    manifest_files = []
    for path, content in artifacts.items():
        checksum = hashlib.sha256(content).hexdigest()
        upload = client.put(
            f"/v1/runs/run-1/files/{path}",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
            content=content,
        )
        assert upload.status_code == 201
        manifest_files.append({"path": path, "sha256": checksum, "size": len(content)})
    commit = client.post(
        "/v1/runs/run-1/commit",
        headers=TOKEN_HEADERS,
        json={"status": "succeeded", "files": manifest_files},
    )
    assert commit.status_code == 200

    older = client.get("/v1/runs/run-1/scenarios/0/7", headers=TOKEN_HEADERS)
    newer = client.get("/v1/runs/run-1/scenarios/1/7", headers=TOKEN_HEADERS)
    assert older.status_code == 200
    assert newer.status_code == 200
    assert older.json()["parameters"] == [
        {"name": "namespace", "value": "older-generation"}
    ]
    assert newer.json()["parameters"] == [
        {"name": "namespace", "value": "newer-generation"}
    ]
    assert older.json()["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 2,
            "normalizedScore": None,
            "query": None,
            "queryType": None,
        }
    ]


@pytest.mark.parametrize("structured", [False, True])
def test_config_validation_resolves_parameters_like_runtime(
    tmp_path: Path, minimal_config, structured: bool
):
    host = (
        "http://a7c68e62d11434c329c4dd481dd565b3-1779572757"
        ".us-east-1.elb.amazonaws.com:8080"
    )
    config = minimal_config.model_dump(mode="json")
    kubeconfig_file = tmp_path / "kubeconfig"
    kubeconfig_file.touch()
    config["kubeconfig_file_path"] = str(kubeconfig_file)
    config.pop("parameters")
    config["health_checks"] = {
        "applications": [{"name": "cart", "url": "$HOST/cart/health"}]
    }
    # YAML's escaped line continuation must not change the host value.
    scalar = f'"{host[:70]}\\\n      {host[70:]}"'
    parameter_yaml = (
        f"  HOST:\n    value: {scalar}\n    is_private: true\n"
        if structured
        else f"  HOST: {scalar}\n"
    )
    source = yaml.safe_dump(config) + "parameters:\n" + parameter_yaml
    config_file = tmp_path / "config.yaml"
    config_file.write_text(source, encoding="utf-8")
    runtime_config = read_config_from_file(str(config_file))
    assert (
        str(runtime_config.health_checks.applications[0].url) == f"{host}/cart/health"
    )
    assert runtime_config.parameters["HOST"].is_private is structured

    client = TestClient(create_app(tmp_path / "artifacts", "service-token"))
    response = client.post(
        "/v1/configs/validate",
        headers=TOKEN_HEADERS,
        json={"configYaml": source},
    )
    assert response.status_code == 200
    assert response.json() == {"valid": True}


def test_config_validation_ignores_missing_private_helper_images(
    tmp_path: Path, minimal_config
):
    config = minimal_config.model_dump(mode="json")
    config["scenario"]["node_cpu_hog"] = {"enable": True}
    inventory = {
        "registryName": "managed",
        "repository": "registry.example.test/krkn/scenarios",
        "availableTags": ["dummy-scenario", "pod-scenarios", "node-cpu-hog"],
        "workloadImageTags": {},
        "orchestratorImage": "registry.example.test/krkn/ai@sha256:" + "a" * 64,
        "resultUploaderImage": "registry.example.test/krkn/uploader@sha256:" + "b" * 64,
    }
    client = TestClient(create_app(tmp_path, "service-token"))

    response = client.post(
        "/v1/configs/validate",
        headers=TOKEN_HEADERS,
        json={
            "configYaml": yaml.safe_dump(config),
            "registryName": "managed",
            "imageInventory": inventory,
        },
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"valid": True}


@pytest.mark.parametrize(
    ("parameters", "error_path"),
    [
        ({}, "health_checks.applications.0.url"),
        ({"HOST": "not-a-url"}, "health_checks.applications.0.url"),
        ({"HOST": None}, "parameters"),
    ],
)
def test_config_validation_rejects_unusable_url_parameters(
    tmp_path: Path, minimal_config, parameters: dict, error_path: str
):
    config = minimal_config.model_dump(mode="json")
    config["parameters"] = parameters
    config["health_checks"] = {
        "applications": [{"name": "cart", "url": "$HOST/cart/health"}]
    }
    client = TestClient(create_app(tmp_path, "service-token"))
    response = client.post(
        "/v1/configs/validate",
        headers=TOKEN_HEADERS,
        json={"configYaml": yaml.safe_dump(config)},
    )
    assert response.status_code == 422
    assert {error["path"] for error in response.json()["errors"]} == {error_path}


def test_typed_partial_results_validation_and_manifest_consistency(
    tmp_path: Path, minimal_config
):
    client = TestClient(create_app(tmp_path, "service-token"))
    auth = TOKEN_HEADERS
    assert client.get("/v1/runs/run-1/summary", headers=auth).json() == {
        "artifactStatus": "not_available",
        "cancelledGeneration": None,
        "resultsFinalized": False,
        "resultsCompleteness": "none",
        "lastCommittedAt": None,
        "completedGenerations": None,
        "currentGeneration": None,
        "completedScenarios": None,
        "configuredGenerations": None,
        "populationSize": None,
        "bestFitness": None,
        "averageFitness": None,
        "baselineFitness": None,
        "fitnessProgression": [],
    }
    assert client.get("/v1/runs/run-1/summary").status_code == 401

    valid_config = yaml.safe_dump(minimal_config.model_dump(mode="json"))
    assert client.post(
        "/v1/configs/validate",
        headers=auth,
        json={"configYaml": valid_config},
    ).json() == {"valid": True}
    invalid_config = minimal_config.model_dump(mode="json")
    invalid_config["kubeconfig_file_path"] = "credential-must-not-leak"
    invalid_config["genetic"]["composition_rate"] = 0.5
    response = client.post(
        "/v1/configs/validate",
        headers=auth,
        json={"configYaml": yaml.safe_dump(invalid_config)},
    )
    assert response.status_code == 422
    assert response.json() == {
        "errors": [{"path": "genetic.composition_rate", "message": "Invalid value"}]
    }
    assert "credential-must-not-leak" not in response.text

    def result_doc(scenario_id, fitness, start, end):
        return {
            "generation_id": 0,
            "scenario_id": scenario_id,
            "scenario": {
                "name": "pod_scenarios",
                "parameters": [{"name": "namespace", "value": "shop"}],
                "origin": "initial",
                "parent_ids": [],
            },
            "cmd": "krkn --scenario pod",
            "log": "logs/scenario.log",
            "returncode": 0,
            "start_time": start,
            "end_time": end,
            "duration_seconds": 10.0,
            "fitness_result": {
                "fitness_score": fitness,
                "scores": [
                    {
                        "id": 1,
                        "fitness_score": fitness / 2,
                        "weighted_score": fitness / 4,
                        "normalized_score": fitness / 100,
                        "query": "up",
                        "query_type": "range",
                    }
                ],
                "health_check_failure_score": 0.25,
                "health_check_response_time_score": 0.5,
                "krkn_failure_score": 0.75,
            },
            "health_check_results": {
                "https://shop.example/health": [
                    {
                        "name": "shop",
                        "timestamp": "2025-01-01T00:00:02+00:00",
                        "response_time": 0.12,
                        "status_code": 200,
                        "success": True,
                        "error": None,
                    },
                    {
                        "name": "shop",
                        "timestamp": "2025-01-01T00:00:05+00:00",
                        "response_time": 0.2,
                        "status_code": 503,
                        "success": False,
                        "error": "unhealthy",
                    },
                ],
            },
        }

    files = {
        "yaml/generation_0/custom-result-name.yaml": yaml.safe_dump(
            result_doc(
                9,
                30.0,
                "2025-01-01T00:00:00+00:00",
                "2025-01-01T00:00:10+00:00",
            )
        ).encode(),
        "yaml/generation_0/custom-baseline-name.yaml": yaml.safe_dump(
            result_doc(
                "baseline",
                15.0,
                "2025-01-01T00:00:00+00:00",
                "2025-01-01T00:01:00+00:00",
            )
        ).encode(),
    }

    def progress(baseline, scenario, *, finalized, completed=0, best=30.0):
        return {
            "completedGenerations": completed,
            "currentGeneration": None if completed else 0,
            "completedScenarios": 1,
            "configuredGenerations": 2,
            "populationSize": 2,
            "bestFitness": best,
            "averageFitness": best,
            "baselineFitness": baseline,
            "fitnessProgression": (
                [{"generation": 0, "best": best, "average": best}] if completed else []
            ),
            "fitnessFinalByScenario": {
                "0:baseline": finalized,
                "0:9": finalized,
            },
            "resultChecksums": {
                "0:baseline": hashlib.sha256(
                    files["yaml/generation_0/custom-baseline-name.yaml"]
                ).hexdigest(),
                "0:9": hashlib.sha256(
                    files["yaml/generation_0/custom-result-name.yaml"]
                ).hexdigest(),
            },
        }

    files["progress.json"] = json.dumps(progress(15.0, 30.0, finalized=False)).encode()

    def commit(current_files, run_status="in_progress"):
        manifest_files = []
        for path, content in current_files.items():
            checksum = hashlib.sha256(content).hexdigest()
            upload = client.put(
                f"/v1/runs/run-1/files/{path}",
                headers={**auth, "X-Checksum-Sha256": checksum},
                content=content,
            )
            assert upload.status_code == 201
            manifest_files.append(
                {"path": path, "sha256": checksum, "size": len(content)}
            )
        response = client.post(
            "/v1/runs/run-1/commit",
            headers=auth,
            json={"status": run_status, "files": manifest_files},
        )
        assert response.status_code == 200
        return client.get("/v1/runs/run-1/results", headers=auth).json()["committedAt"]

    committed_at = commit(files)
    projection_path = tmp_path / ".result-views/run-1/projection.json"
    assert projection_path.is_file()
    assert (
        ".result-views" not in client.get("/v1/runs/run-1/results", headers=auth).text
    )
    restarted = TestClient(create_app(tmp_path, "service-token"))
    assert restarted.get("/v1/runs/run-1/summary", headers=auth).status_code == 200
    assert restarted.get("/v1/runs/run-1/scenarios", headers=auth).status_code == 200
    assert (
        restarted.get("/v1/runs/run-1/scenarios/0/9", headers=auth).status_code == 200
    )
    cached_view = json.loads(projection_path.read_text())
    body_reference = cached_view["details"]["0:9"]
    body_path = (
        projection_path.parent
        / "views"
        / cached_view["viewId"]
        / body_reference["file"]
    )
    body_path.write_text("corrupt cached detail")
    assert restarted.get("/v1/runs/run-1/summary", headers=auth).status_code == 200
    assert restarted.get("/v1/runs/run-1/scenarios", headers=auth).status_code == 200
    repaired = restarted.get("/v1/runs/run-1/scenarios/0/9", headers=auth)
    assert repaired.status_code == 200
    assert repaired.json()["fitnessState"] == "provisional"
    summary = client.get("/v1/runs/run-1/summary", headers=auth)
    assert summary.status_code == 200
    assert summary.json() == {
        "artifactStatus": "in_progress",
        "cancelledGeneration": None,
        "resultsFinalized": False,
        "resultsCompleteness": "partial",
        "lastCommittedAt": committed_at,
        "completedGenerations": 0,
        "currentGeneration": 0,
        "completedScenarios": 1,
        "configuredGenerations": 2,
        "populationSize": 2,
        "bestFitness": None,
        "averageFitness": None,
        "baselineFitness": None,
        "fitnessProgression": [],
    }
    index = client.get("/v1/runs/run-1/scenarios", headers=auth)
    assert index.status_code == 200
    scenarios_by_id = {row["scenarioId"]: row for row in index.json()["scenarios"]}
    assert scenarios_by_id == {
        "baseline": {
            "generation": 0,
            "scenarioId": "baseline",
            "scenarioType": "pod_scenarios",
            "outcome": "succeeded",
            "durationSeconds": 10.0,
            "fitnessScore": None,
            "fitnessState": "provisional",
        },
        "9": {
            "generation": 0,
            "scenarioId": "9",
            "scenarioType": "pod_scenarios",
            "outcome": "succeeded",
            "durationSeconds": 10.0,
            "fitnessScore": None,
            "fitnessState": "provisional",
        },
    }
    assert [row["scenarioId"] for row in index.json()["scenarios"]] == [
        "baseline",
        "9",
    ]
    assert "pagination" not in index.json()
    for query in ("?page=2", "?limit=1", "?search=baseline", "?sort=scenarioId"):
        assert (
            client.get(f"/v1/runs/run-1/scenarios{query}", headers=auth).status_code
            == 400
        )
    baseline_detail = client.get("/v1/runs/run-1/scenarios/0/baseline", headers=auth)
    assert baseline_detail.json()["fitnessResult"]["fitnessScore"] is None
    assert baseline_detail.json()["fitnessState"] == "provisional"
    detail = client.get("/v1/runs/run-1/scenarios/0/9", headers=auth).json()
    assert detail["fitnessResult"]["fitnessScore"] is None
    assert detail["fitnessState"] == "provisional"
    assert detail["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 15.0,
            "normalizedScore": None,
            "query": "up",
            "queryType": "range",
        }
    ]
    assert [sample["responseTimeSeconds"] for sample in detail["healthChecks"]] == [
        0.12,
        0.2,
    ]
    assert [sample["elapsedSeconds"] for sample in detail["healthChecks"]] == [
        2.0,
        5.0,
    ]

    previous_scenario_bytes = files["yaml/generation_0/custom-result-name.yaml"]
    files["yaml/generation_0/custom-result-name.yaml"] = yaml.safe_dump(
        result_doc(
            9,
            75.0,
            "2025-01-01T00:00:00+00:00",
            "2025-01-01T00:00:10+00:00",
        )
    ).encode()
    # A staged replacement stays private until the next complete manifest commit.
    changed_checksum = hashlib.sha256(
        files["yaml/generation_0/custom-result-name.yaml"]
    ).hexdigest()
    assert (
        client.put(
            "/v1/runs/run-1/files/yaml/generation_0/custom-result-name.yaml",
            headers={**auth, "X-Checksum-Sha256": changed_checksum},
            content=files["yaml/generation_0/custom-result-name.yaml"],
        ).status_code
        == 201
    )
    assert client.get("/v1/runs/run-1/summary", headers=auth).status_code == 200
    assert client.get("/v1/runs/run-1/scenarios", headers=auth).status_code == 200
    assert (
        client.get("/v1/runs/run-1/scenarios/0/9", headers=auth).json()["fitnessState"]
        == "provisional"
    )
    assert (
        client.get(
            "/v1/runs/run-1/files/yaml/generation_0/custom-result-name.yaml",
            headers=auth,
        ).content
        == previous_scenario_bytes
    )

    files["progress.json"] = json.dumps(
        progress(21.0, 75.0, finalized=True, completed=1, best=75.0)
    ).encode()
    files["yaml/generation_0/custom-baseline-name.yaml"] = yaml.safe_dump(
        result_doc(
            "baseline",
            21.0,
            "2025-01-01T00:00:00+00:00",
            "2025-01-01T00:01:00+00:00",
        )
    ).encode()
    # Refresh the baseline checksum after its normalized artifact is replaced.
    files["progress.json"] = json.dumps(
        progress(21.0, 75.0, finalized=True, completed=1, best=75.0)
    ).encode()
    committed_at = commit(files)
    complete_index = client.get("/v1/runs/run-1/scenarios", headers=auth)
    assert complete_index.status_code == 200
    assert len(complete_index.json()["scenarios"]) == 2
    baseline_row = next(
        row
        for row in complete_index.json()["scenarios"]
        if row["scenarioId"] == "baseline"
    )
    assert baseline_row["fitnessScore"] == 21.0
    assert baseline_row["fitnessState"] == "final"
    baseline_detail = client.get(
        "/v1/runs/run-1/scenarios/0/baseline", headers=auth
    ).json()
    assert baseline_detail["fitnessResult"]["fitnessScore"] == 21.0
    assert baseline_detail["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 10.5,
            "normalizedScore": 0.21,
            "query": "up",
            "queryType": "range",
        }
    ]
    assert baseline_detail["fitnessState"] == "final"
    detail = client.get("/v1/runs/run-1/scenarios/0/9", headers=auth).json()
    assert detail["fitnessResult"]["fitnessScore"] == 75.0
    assert detail["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 37.5,
            "normalizedScore": 0.75,
            "query": "up",
            "queryType": "range",
        }
    ]
    assert detail["fitnessState"] == "final"
    assert client.get("/v1/runs/run-1/summary", headers=auth).json()[
        "fitnessProgression"
    ] == [{"generation": 0, "best": 75.0, "average": 75.0}]

    files["results.json"] = json.dumps(
        {
            "config": {"generations": 2, "population_size": 2},
            "summary": {
                "generations_completed": 1,
                "total_scenarios_executed": 1,
                "best_fitness_score": 75.0,
                "average_fitness_score": 75.0,
            },
            "baseline": {"fitness_score": 21.0},
            "fitness_progression": [{"generation": 0, "best": 75.0, "average": 75.0}],
        }
    ).encode()
    committed_at = commit(files, "succeeded")
    assert client.get("/v1/runs/run-1/summary", headers=auth).json() == {
        "artifactStatus": "succeeded",
        "cancelledGeneration": None,
        "resultsFinalized": True,
        "resultsCompleteness": "complete",
        "lastCommittedAt": committed_at,
        "completedGenerations": 1,
        "currentGeneration": None,
        "completedScenarios": 1,
        "configuredGenerations": 2,
        "populationSize": 2,
        "bestFitness": 75.0,
        "averageFitness": 75.0,
        "baselineFitness": 21.0,
        "fitnessProgression": [{"generation": 0, "best": 75.0, "average": 75.0}],
    }
    final_index = client.get("/v1/runs/run-1/scenarios", headers=auth)
    assert final_index.status_code == 200
    assert len(final_index.json()["scenarios"]) == 2
    assert {path.name for path in projection_path.parent.iterdir()} == {
        "projection.json",
        "views",
    }
    assert len(list((projection_path.parent / "views").iterdir())) == 1
    assert (
        client.get("/v1/runs/run-1/scenarios?limit=501", headers=auth).status_code
        == 400
    )


def test_scenario_index_returns_all_committed_rows_without_pagination(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    auth = TOKEN_HEADERS
    files = {}
    checksums = {}
    for scenario_id in range(101):
        path = f"json/generation_0/custom-name-{scenario_id}.json"
        content = json.dumps(
            {
                "generation_id": 0,
                "scenario_id": scenario_id,
                "scenario": {"name": "pod_scenarios"},
                "returncode": 0,
                "duration_seconds": 1,
                "fitness_result": {"fitness_score": scenario_id, "scores": []},
            }
        ).encode()
        files[path] = content
        checksums[f"0:{scenario_id}"] = hashlib.sha256(content).hexdigest()
    files["progress.json"] = json.dumps(
        {
            "completedGenerations": 0,
            "fitnessFinalByScenario": {key: False for key in checksums},
            "resultChecksums": checksums,
        }
    ).encode()

    manifest_files = []
    for path, content in files.items():
        checksum = hashlib.sha256(content).hexdigest()
        upload = client.put(
            f"/v1/runs/run-many/files/{path}",
            headers={**auth, "X-Checksum-Sha256": checksum},
            content=content,
        )
        assert upload.status_code == 201
        manifest_files.append({"path": path, "sha256": checksum, "size": len(content)})
    assert (
        client.post(
            "/v1/runs/run-many/commit",
            headers=auth,
            json={"status": "in_progress", "files": manifest_files},
        ).status_code
        == 200
    )

    response = client.get("/v1/runs/run-many/scenarios", headers=auth)
    assert response.status_code == 200
    scenarios = response.json()["scenarios"]
    assert len(scenarios) == 101
    assert {row["scenarioId"] for row in scenarios} == {
        str(scenario_id) for scenario_id in range(101)
    }


def test_failed_later_generation_preserves_only_completed_fitness(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))
    auth = TOKEN_HEADERS

    def scenario_doc(generation, scenario_id, total, *, finalized_query):
        return yaml.safe_dump(
            {
                "generation_id": generation,
                "scenario_id": scenario_id,
                "scenario": {"name": "pod_scenarios", "parameters": []},
                "returncode": 0 if generation == 0 else 1,
                "duration_seconds": 1.0,
                "fitness_result": {
                    "fitness_score": total,
                    "scores": [
                        {
                            "id": 1,
                            "fitness_score": total / 2,
                            "normalized_score": 0.5,
                            "query": finalized_query,
                            "query_type": "point",
                        }
                    ],
                },
            }
        ).encode()

    artifacts = {
        "yaml/generation_0/scenario-7.yaml": scenario_doc(
            0, 7, 80, finalized_query="up"
        ),
        "yaml/generation_0/scenario-8.yaml": scenario_doc(
            0, 8, 10, finalized_query="up"
        ),
        "yaml/generation_1/scenario-9.yaml": scenario_doc(
            1, 9, 999, finalized_query="later"
        ),
    }
    files = {}
    checksums = {}
    for path, content in artifacts.items():
        files[path] = content
        generation = int(path.split("/")[1].removeprefix("generation_"))
        scenario_id = path.rsplit("-", 1)[1].split(".", 1)[0]
        checksums[f"{generation}:{scenario_id}"] = hashlib.sha256(content).hexdigest()
    files["progress.json"] = json.dumps(
        {
            "completedGenerations": 1,
            "currentGeneration": 1,
            "completedScenarios": 3,
            "configuredGenerations": 3,
            "populationSize": 2,
            "bestFitness": 999,
            "averageFitness": 999,
            "baselineFitness": 999,
            "fitnessProgression": [
                {"generation": 0, "best": 999, "average": 999},
                {"generation": 1, "best": 1000, "average": 1000},
            ],
            "fitnessFinalByScenario": {
                "0:7": True,
                "0:8": True,
                "1:9": False,
            },
            "resultChecksums": checksums,
        }
    ).encode()
    files["results.json"] = json.dumps(
        {
            "config": {"generations": 3, "population_size": 2},
            "summary": {
                "generations_completed": 1,
                "total_scenarios_executed": 3,
                "best_fitness_score": 999,
                "average_fitness_score": 999,
            },
            "baseline": {"fitness_score": 999},
            "fitness_progression": [
                {"generation": 0, "best": 999, "average": 999},
                {"generation": 1, "best": 1000, "average": 1000},
            ],
        }
    ).encode()

    manifest_files = []
    for path, content in files.items():
        checksum = hashlib.sha256(content).hexdigest()
        assert (
            client.put(
                f"/v1/runs/run-failed/files/{path}",
                headers={**auth, "X-Checksum-Sha256": checksum},
                content=content,
            ).status_code
            == 201
        )
        manifest_files.append({"path": path, "sha256": checksum, "size": len(content)})
    assert (
        client.post(
            "/v1/runs/run-failed/commit",
            headers=auth,
            json={"status": "in_progress", "files": manifest_files},
        ).status_code
        == 200
    )
    committed_at = client.get("/v1/runs/run-failed/results", headers=auth).json()[
        "committedAt"
    ]
    in_progress = client.get("/v1/runs/run-failed/summary", headers=auth).json()
    assert in_progress == {
        "artifactStatus": "in_progress",
        "cancelledGeneration": None,
        "resultsFinalized": False,
        "resultsCompleteness": "partial",
        "lastCommittedAt": committed_at,
        "completedGenerations": 1,
        "currentGeneration": 1,
        "completedScenarios": 3,
        "configuredGenerations": 3,
        "populationSize": 2,
        "bestFitness": 80,
        "averageFitness": 45,
        "baselineFitness": None,
        "fitnessProgression": [{"generation": 0, "best": 80, "average": 45}],
    }
    partial_rows = {
        row["scenarioId"]: row
        for row in client.get("/v1/runs/run-failed/scenarios", headers=auth).json()[
            "scenarios"
        ]
    }
    assert partial_rows["7"]["fitnessScore"] == 80
    assert partial_rows["9"]["fitnessScore"] is None
    assert partial_rows["9"]["fitnessState"] == "provisional"
    assert (
        client.post(
            "/v1/runs/run-failed/commit",
            headers=auth,
            json={"status": "failed", "files": manifest_files},
        ).status_code
        == 200
    )
    committed_at = client.get("/v1/runs/run-failed/results", headers=auth).json()[
        "committedAt"
    ]
    summary = client.get("/v1/runs/run-failed/summary", headers=auth).json()
    assert summary == {
        "artifactStatus": "failed",
        "cancelledGeneration": None,
        "resultsFinalized": True,
        "resultsCompleteness": "partial",
        "lastCommittedAt": committed_at,
        "completedGenerations": 1,
        "currentGeneration": None,
        "completedScenarios": 3,
        "configuredGenerations": 3,
        "populationSize": 2,
        "bestFitness": 80,
        "averageFitness": 45,
        "baselineFitness": None,
        "fitnessProgression": [{"generation": 0, "best": 80, "average": 45}],
    }
    rows = {
        row["scenarioId"]: row
        for row in client.get("/v1/runs/run-failed/scenarios", headers=auth).json()[
            "scenarios"
        ]
    }
    assert rows["7"]["fitnessScore"] == 80
    assert rows["9"]["fitnessScore"] is None
    assert rows["9"]["fitnessState"] == "unfinalized"
    detail = client.get("/v1/runs/run-failed/scenarios/1/9", headers=auth).json()
    assert detail["fitnessResult"]["fitnessScore"] is None
    assert detail["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 499.5,
            "normalizedScore": None,
            "query": "later",
            "queryType": "point",
        }
    ]
    assert detail["fitnessState"] == "unfinalized"


def _commit_summary_run(client, uid, results, run_status):
    """Commit one finalized scenario plus progress.json and the given results.json."""
    scenario = yaml.safe_dump(
        {
            "generation_id": 0,
            "scenario_id": 1,
            "scenario": {"name": "pod_scenarios", "parameters": []},
            "returncode": 0,
            "duration_seconds": 1.0,
            "fitness_result": {"fitness_score": 5, "scores": []},
        }
    ).encode()
    files = {
        "yaml/generation_0/scenario-1.yaml": scenario,
        "progress.json": json.dumps(
            {
                "completedGenerations": 1,
                "currentGeneration": 1,
                "completedScenarios": 1,
                "configuredGenerations": 3,
                "populationSize": 2,
                "fitnessFinalByScenario": {"0:1": True},
                "resultChecksums": {"0:1": hashlib.sha256(scenario).hexdigest()},
            }
        ).encode(),
        "results.json": json.dumps(results).encode(),
    }
    manifest_files = []
    for path, content in files.items():
        checksum = hashlib.sha256(content).hexdigest()
        assert (
            client.put(
                f"/v1/runs/{uid}/files/{path}",
                headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
                content=content,
            ).status_code
            == 201
        )
        manifest_files.append({"path": path, "sha256": checksum, "size": len(content)})
    assert (
        client.post(
            f"/v1/runs/{uid}/commit",
            headers=TOKEN_HEADERS,
            json={"status": run_status, "files": manifest_files},
        ).status_code
        == 200
    )
    return client.get(f"/v1/runs/{uid}/summary", headers=TOKEN_HEADERS).json()


@pytest.mark.parametrize("run_status", ["failed", "cancelled"])
def test_terminal_summary_without_results_config_uses_progress(
    tmp_path: Path, run_status: str
):
    """The CLI's results.json has only a status when a run fails or is cancelled
    before engine.save(); the summary keeps the configured values from progress."""
    client = TestClient(create_app(tmp_path, "service-token"))

    summary = _commit_summary_run(
        client, "run-ended", {"status": run_status}, run_status
    )

    assert summary["artifactStatus"] == run_status
    assert summary["configuredGenerations"] == 3
    assert summary["populationSize"] == 2


def test_terminal_summary_prefers_results_config_over_progress(tmp_path: Path):
    client = TestClient(create_app(tmp_path, "service-token"))

    summary = _commit_summary_run(
        client,
        "run-done",
        {"status": "succeeded", "config": {"generations": 5, "population_size": 4}},
        "succeeded",
    )

    assert summary["configuredGenerations"] == 5
    assert summary["populationSize"] == 4


def test_cancelled_generation_keeps_raw_scores_and_finalizes_prior_fitness(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    auth = TOKEN_HEADERS
    documents = {}
    checksums = {}
    scenarios = [
        (0, 7, 80.0, "succeeded", 0, True),
        (0, 8, 10.0, "succeeded", 0, True),
        (1, 9, 999.0, "succeeded", 0, True),
        (1, 10, 888.0, "cancelled", -15, False),
    ]
    for generation, scenario_id, fitness, outcome, returncode, finalized in scenarios:
        path = f"json/generation_{generation}/scenario-{scenario_id}.json"
        content = json.dumps(
            {
                "generation_id": generation,
                "scenario_id": scenario_id,
                "scenario": {"name": "pod_scenarios"},
                "outcome": outcome,
                "returncode": returncode,
                "duration_seconds": 1.0,
                "fitness_result": {
                    "fitness_score": fitness,
                    "scores": [
                        {
                            "id": 1,
                            "fitness_score": fitness / 2,
                            "normalized_score": 0.99,
                            "query": "up",
                            "query_type": "point",
                        }
                    ],
                },
            }
        ).encode()
        documents[path] = content
        key = f"{generation}:{scenario_id}"
        checksums[key] = hashlib.sha256(content).hexdigest()

    documents["progress.json"] = json.dumps(
        {
            "status": "cancelled",
            "cancelledGeneration": 1,
            "completedGenerations": 1,
            "currentGeneration": 1,
            "completedScenarios": 3,
            "configuredGenerations": 3,
            "populationSize": 2,
            "fitnessFinalByScenario": {
                f"{generation}:{scenario_id}": finalized
                for generation, scenario_id, _fitness, _outcome, _rc, finalized in scenarios
            },
            "resultChecksums": checksums,
        }
    ).encode()
    documents["results.json"] = json.dumps(
        {
            "config": {"generations": 3, "population_size": 2},
            "summary": {
                "generations_completed": 2,
                "total_scenarios_executed": 4,
                "best_fitness_score": 999.0,
                "average_fitness_score": 999.0,
            },
        }
    ).encode()

    manifest_files = []
    for path, content in documents.items():
        checksum = hashlib.sha256(content).hexdigest()
        assert (
            client.put(
                f"/v1/runs/cancelled/files/{path}",
                headers={**auth, "X-Checksum-Sha256": checksum},
                content=content,
            ).status_code
            == 201
        )
        manifest_files.append({"path": path, "sha256": checksum, "size": len(content)})
    assert (
        client.post(
            "/v1/runs/cancelled/commit",
            headers=auth,
            json={"status": "cancelled", "files": manifest_files},
        ).status_code
        == 200
    )
    committed_at = client.get("/v1/runs/cancelled/results", headers=auth).json()[
        "committedAt"
    ]
    summary = client.get("/v1/runs/cancelled/summary", headers=auth).json()
    assert summary == {
        "artifactStatus": "cancelled",
        "cancelledGeneration": 1,
        "resultsFinalized": True,
        "resultsCompleteness": "partial",
        "lastCommittedAt": committed_at,
        "completedGenerations": 1,
        "currentGeneration": 1,
        "completedScenarios": 3,
        "configuredGenerations": 3,
        "populationSize": 2,
        "bestFitness": 80.0,
        "averageFitness": 45.0,
        "baselineFitness": None,
        "fitnessProgression": [{"generation": 0, "best": 80.0, "average": 45.0}],
    }
    rows = {
        (row["generation"], row["scenarioId"]): row
        for row in client.get("/v1/runs/cancelled/scenarios", headers=auth).json()[
            "scenarios"
        ]
    }
    assert rows[(0, "7")]["fitnessScore"] == 80.0
    assert rows[(0, "7")]["fitnessState"] == "final"
    assert rows[(1, "9")]["outcome"] == "succeeded"
    assert rows[(1, "9")]["fitnessScore"] is None
    assert rows[(1, "9")]["fitnessState"] == "cancelled"
    assert rows[(1, "10")]["outcome"] == "cancelled"
    assert rows[(1, "10")]["fitnessScore"] is None
    assert rows[(1, "10")]["fitnessState"] == "cancelled"

    detail = client.get("/v1/runs/cancelled/scenarios/1/9", headers=auth).json()
    assert detail["outcome"] == "succeeded"
    assert detail["fitnessResult"]["fitnessScore"] is None
    assert detail["fitnessResult"]["scores"] == [
        {
            "id": 1,
            "rawScore": 499.5,
            "normalizedScore": None,
            "query": "up",
            "queryType": "point",
        }
    ]
    assert detail["fitnessState"] == "cancelled"


def test_cancelled_summary_fallback_excludes_interrupted_scenarios(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    documents = {}
    checksums = {}
    for generation, scenario_id, outcome in (
        (0, 1, "succeeded"),
        (1, 2, "cancelled"),
    ):
        path = f"json/generation_{generation}/scenario-{scenario_id}.json"
        content = json.dumps(
            {
                "generation_id": generation,
                "scenario_id": scenario_id,
                "scenario": {"name": "pod_scenarios"},
                "outcome": outcome,
                "returncode": 0 if outcome == "succeeded" else -15,
                "fitness_result": {"fitness_score": 10.0},
            }
        ).encode()
        documents[path] = content
        checksums[f"{generation}:{scenario_id}"] = hashlib.sha256(content).hexdigest()
    documents["progress.json"] = json.dumps(
        {
            "status": "cancelled",
            "cancelledGeneration": 1,
            "completedGenerations": 1,
            "fitnessFinalByScenario": {"0:1": True, "1:2": False},
            "resultChecksums": checksums,
        }
    ).encode()
    documents["results.json"] = json.dumps(
        {
            "config": {"generations": 2, "population_size": 1},
            "summary": {
                "generations_completed": 1,
                "total_scenarios_executed": 2,
            },
        }
    ).encode()

    entries = []
    for path, content in documents.items():
        checksum = hashlib.sha256(content).hexdigest()
        response = client.put(
            f"/v1/runs/cancelled-fallback/files/{path}",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
            content=content,
        )
        assert response.status_code == 201
        entries.append({"path": path, "sha256": checksum, "size": len(content)})
    response = client.post(
        "/v1/runs/cancelled-fallback/commit",
        headers=TOKEN_HEADERS,
        json={"status": "cancelled", "files": entries},
    )
    assert response.status_code == 200
    summary = client.get(
        "/v1/runs/cancelled-fallback/summary", headers=TOKEN_HEADERS
    ).json()
    assert summary["completedScenarios"] == 1


def test_committed_revisions_stay_readable_and_failed_validation_is_not_published(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    auth = TOKEN_HEADERS
    path = "reports/result.txt"
    first = b"first complete snapshot"
    second = b"second complete snapshot"

    def entry(content: bytes) -> dict[str, object]:
        return {
            "path": path,
            "sha256": hashlib.sha256(content).hexdigest(),
            "size": len(content),
        }

    assert (
        client.put(
            f"/v1/runs/revisions/files/{path}",
            headers={
                **auth,
                "X-Checksum-Sha256": hashlib.sha256(first).hexdigest(),
            },
            content=first,
        ).status_code
        == 201
    )
    first_entry = entry(first)
    assert (
        client.post(
            "/v1/runs/revisions/commit",
            headers=auth,
            json={"status": "in_progress", "files": [first_entry]},
        ).status_code
        == 200
    )
    first_manifest = client.get("/v1/runs/revisions/results", headers=auth).json()
    assert first_manifest["files"] == [first_entry]
    assert isinstance(first_manifest["committedAt"], str)

    second_entry = entry(second)
    assert (
        client.put(
            f"/v1/runs/revisions/files/{path}",
            headers={
                **auth,
                "X-Checksum-Sha256": hashlib.sha256(second).hexdigest(),
            },
            content=second,
        ).status_code
        == 201
    )
    assert client.get(f"/v1/runs/revisions/files/{path}", headers=auth).content == first
    broken_path = "yaml/generation_0/broken.yaml"
    broken = b"generation_id: ["
    broken_entry = {
        "path": broken_path,
        "sha256": hashlib.sha256(broken).hexdigest(),
        "size": len(broken),
    }
    assert (
        client.put(
            f"/v1/runs/revisions/files/{broken_path}",
            headers={**auth, "X-Checksum-Sha256": broken_entry["sha256"]},
            content=broken,
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/v1/runs/revisions/commit",
            headers=auth,
            json={"status": "in_progress", "files": [second_entry, broken_entry]},
        ).status_code
        == 502
    )
    assert (
        client.get("/v1/runs/revisions/results", headers=auth).json() == first_manifest
    )
    assert client.get(f"/v1/runs/revisions/files/{path}", headers=auth).content == first
    assert (
        client.get(f"/v1/runs/revisions/files/{broken_path}", headers=auth).status_code
        == 404
    )

    assert (
        client.post(
            "/v1/runs/revisions/commit",
            headers=auth,
            json={"status": "in_progress", "files": [second_entry]},
        ).status_code
        == 200
    )
    second_manifest = client.get("/v1/runs/revisions/results", headers=auth).json()
    assert second_manifest["files"] == [second_entry]
    assert (
        client.get(
            f"/v1/runs/revisions/files/{path}",
            params={"sha256": first_entry["sha256"]},
            headers=auth,
        ).content
        == first
    )
    assert (
        client.get(
            f"/v1/runs/revisions/files/{path}",
            params={"sha256": second_entry["sha256"]},
            headers=auth,
        ).content
        == second
    )

    assert (
        client.post(
            "/v1/runs/revisions/commit",
            headers=auth,
            json={"status": "succeeded", "files": [second_entry]},
        ).status_code
        == 200
    )
    third = b"late terminal overwrite"
    assert (
        client.put(
            f"/v1/runs/revisions/files/{path}",
            headers={
                **auth,
                "X-Checksum-Sha256": hashlib.sha256(third).hexdigest(),
            },
            content=third,
        ).status_code
        == 409
    )
    assert (
        client.get(f"/v1/runs/revisions/files/{path}", headers=auth).content == second
    )


def test_invalid_yaml_checkpoint_is_rejected_before_publication(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    payload = b"generation_id: ["
    checksum = hashlib.sha256(payload).hexdigest()
    assert (
        client.put(
            "/v1/runs/run-1/files/yaml/generation_0/custom.yaml",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
            content=payload,
        ).status_code
        == 201
    )
    response = client.post(
        "/v1/runs/run-1/commit",
        headers=TOKEN_HEADERS,
        json={
            "status": "in_progress",
            "files": [
                {
                    "path": "yaml/generation_0/custom.yaml",
                    "sha256": checksum,
                    "size": len(payload),
                }
            ],
        },
    )
    assert response.status_code == 502
    assert response.json()["detail"] == "invalid committed artifact"
    assert (
        client.get("/v1/runs/run-1/results", headers=TOKEN_HEADERS).status_code == 404
    )
    summary = client.get("/v1/runs/run-1/summary", headers=TOKEN_HEADERS)
    assert summary.status_code == 200
    assert summary.json()["artifactStatus"] == "not_available"


def test_cached_offspring_keep_distinct_artifacts_and_consistent_api_counts(
    genetic_algorithm, tmp_path, monkeypatch
):
    engine = genetic_algorithm
    engine.config.baseline.enable = False
    engine.config.fitness_function.items = []
    engine.algo_config.population_size = 4
    engine.algo_config.generations = 2
    engine.algo_config.crossover_rate = 0.0
    engine.algo_config.mutation_rate = 0.0
    engine.algo_config.composition_rate = 0.0
    engine.algo_config.population_injection_rate = 0.0
    engine.current_scenario_mutation_rate = 0.0
    parents = [
        DummyScenario(
            cluster_components=engine.config.cluster_components,
            origin=ScenarioOrigin.INITIAL,
        )
        for _ in range(4)
    ]
    for parent, score in zip(parents, [10, 30, 50, 90]):
        parent.end.value = score
    pairs = iter([(parents[0], parents[1]), (parents[0], parents[3])])
    monkeypatch.setattr(engine, "create_population", lambda size: parents)
    monkeypatch.setattr(engine, "select_parents", lambda results: next(pairs))

    def evaluate(scenario, generation):
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        return CommandRunResult(
            generation_id=generation,
            scenario=scenario,
            cmd="",
            log="original measurement",
            returncode=0,
            start_time=now,
            end_time=now,
            fitness_result=FitnessResult(fitness_score=float(scenario.end.value)),
        )

    engine.krkn_client.run.side_effect = evaluate
    engine.simulate()
    client = TestClient(create_app(tmp_path, "service-token"))
    output = Path(engine.output_dir)

    def publish(run_status):
        entries = []
        for path in sorted(output.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(output).as_posix()
            if relative not in {
                "progress.json",
                "results.json",
            } and not relative.startswith("yaml/"):
                continue
            content = path.read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            response = client.put(
                f"/v1/runs/cached/files/{relative}",
                headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
                content=content,
            )
            assert response.status_code == 201
            entries.append({"path": relative, "sha256": checksum, "size": len(content)})
        response = client.post(
            "/v1/runs/cached/commit",
            headers=TOKEN_HEADERS,
            json={"files": entries, "status": run_status},
        )
        assert response.status_code == 200

    publish("in_progress")
    live = client.get("/v1/runs/cached/summary", headers=TOKEN_HEADERS).json()
    engine.save()
    publish("succeeded")
    final = client.get("/v1/runs/cached/summary", headers=TOKEN_HEADERS).json()
    response = client.get("/v1/runs/cached/scenarios", headers=TOKEN_HEADERS)
    assert response.status_code == 200
    rows = response.json()["scenarios"]
    children = [row for row in rows if row["generation"] == 1]

    assert engine.krkn_client.run.call_count == 4
    assert live["completedScenarios"] == final["completedScenarios"] == 8
    assert len(rows) == 8
    assert len({row["scenarioId"] for row in rows}) == 8
    assert sorted(row["fitnessScore"] for row in children) == [10, 10, 30, 90]
    assert (
        final["fitnessProgression"]
        == live["fitnessProgression"]
        == [
            {"generation": 0, "best": 90, "average": 45},
            {"generation": 1, "best": 90, "average": 35},
        ]
    )
    raw = json.loads((output / "results.json").read_text())
    assert raw["summary"]["total_scenarios_executed"] == 4
    assert (
        raw["summary"]["average_fitness_score"]
        == live["averageFitness"]
        == final["averageFitness"]
        == 40.0
    )
    assert final["fitnessProgression"] == raw["fitness_progression"]
    for row in children:
        response = client.get(
            f"/v1/runs/cached/scenarios/1/{row['scenarioId']}",
            headers=TOKEN_HEADERS,
        )
        assert response.status_code == 200
        assert response.json()["origin"] == "crossover"
        assert response.json()["fitnessState"] == "final"


@pytest.mark.parametrize(
    "uid",
    ["run-delete", "missing-run"],
)
def test_delete_run_is_authenticated_idempotent_and_removes_both_trees(
    tmp_path: Path, uid: str
):
    root = tmp_path
    client = TestClient(create_app(root, "service-token"))
    if uid == "run-delete":
        run = root / "runs" / uid
        run.mkdir(parents=True)
        (run / ".uncommitted").write_text("uncommitted")
        cache = root / ".result-views" / uid
        (cache / "views" / ".view-old").mkdir(parents=True)
        (cache / "projection.json").write_text("{}")
        (cache / "views" / ".view-old" / "detail.json").write_text("{}")
        other_run = root / "runs" / "other-run"
        other_run.mkdir(parents=True)
        (other_run / "keep.txt").write_text("keep")
        other_cache = root / ".result-views" / "other-run"
        other_cache.mkdir(parents=True)
        (other_cache / "keep.json").write_text("{}")
    assert client.delete(f"/v1/runs/{uid}").status_code == 401

    first = client.delete(f"/v1/runs/{uid}", headers=TOKEN_HEADERS)
    second = client.delete(f"/v1/runs/{uid}", headers=TOKEN_HEADERS)
    assert first.status_code == second.status_code == 204
    assert (root / ".deleted-runs" / uid).is_file()
    if uid == "run-delete":
        assert not (root / "runs" / uid).exists()
        assert not (root / ".result-views" / uid).exists()
        assert (root / "runs" / "other-run" / "keep.txt").read_text() == "keep"
        assert (root / ".result-views" / "other-run" / "keep.json").is_file()


def test_tombstone_survives_store_restart_and_fences_reads_and_writes(
    tmp_path: Path,
):
    first_client = TestClient(create_app(tmp_path, "service-token"))
    assert (
        first_client.delete("/v1/runs/restarted", headers=TOKEN_HEADERS).status_code
        == 204
    )

    client = TestClient(create_app(tmp_path, "service-token"))
    for path in (
        "/v1/runs/restarted/results",
        "/v1/runs/restarted/summary",
        "/v1/runs/restarted/scenarios",
        "/v1/runs/restarted/files/result.txt",
    ):
        assert client.get(path, headers=TOKEN_HEADERS).status_code == 410
    checksum = hashlib.sha256(b"late").hexdigest()
    assert (
        client.put(
            "/v1/runs/restarted/files/result.txt",
            headers={**TOKEN_HEADERS, "X-Checksum-SHA256": checksum},
            content=b"late",
        ).status_code
        == 410
    )
    assert (
        client.post(
            "/v1/runs/restarted/commit",
            headers=TOKEN_HEADERS,
            json={"status": "in_progress", "files": []},
        ).status_code
        == 410
    )
    assert not (tmp_path / "runs" / "restarted").exists()
    assert not (tmp_path / ".result-views" / "restarted").exists()


def test_delete_rejects_invalid_uid_and_does_not_follow_run_symlinks(
    tmp_path: Path,
):
    client = TestClient(create_app(tmp_path, "service-token"))
    assert client.delete("/v1/runs/%2E%2E", headers=TOKEN_HEADERS).status_code == 422
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir(exist_ok=True)
    (outside / "keep.txt").write_text("keep")
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "linked-run").symlink_to(outside, target_is_directory=True)

    response = client.delete("/v1/runs/linked-run", headers=TOKEN_HEADERS)
    assert response.status_code == 204
    assert not (runs / "linked-run").exists()
    assert (outside / "keep.txt").read_text() == "keep"
    (outside / "keep.txt").unlink()
    outside.rmdir()


def test_delete_retry_finishes_after_partial_filesystem_failure(
    tmp_path: Path, monkeypatch
):
    client = TestClient(
        create_app(tmp_path, "service-token"), raise_server_exceptions=False
    )
    run = tmp_path / "runs" / "partial"
    run.mkdir(parents=True)
    (run / "artifact").write_text("data")
    cache = tmp_path / ".result-views" / "partial"
    cache.mkdir(parents=True)
    (cache / "projection.json").write_text("{}")
    real_rmtree = server_module.shutil.rmtree
    failed = False

    def fail_cache_once(path, *args, **kwargs):
        nonlocal failed
        if Path(path) == cache and not failed:
            failed = True
            raise OSError("simulated partial delete")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(server_module.shutil, "rmtree", fail_cache_once)
    response = client.delete("/v1/runs/partial", headers=TOKEN_HEADERS)
    assert response.status_code == 500
    assert (tmp_path / ".deleted-runs" / "partial").is_file()
    assert not run.exists()
    assert cache.exists()

    monkeypatch.setattr(server_module.shutil, "rmtree", real_rmtree)
    assert client.delete("/v1/runs/partial", headers=TOKEN_HEADERS).status_code == 204
    assert not cache.exists()


def test_streaming_upload_started_before_delete_cannot_recreate_run(
    tmp_path: Path,
):
    store = ArtifactStore(tmp_path)
    payload = b"streamed before deletion"
    checksum = hashlib.sha256(payload).hexdigest()
    upload_started = threading.Event()
    resume_upload = threading.Event()
    delete_finished = threading.Event()
    result = {}
    errors = {}

    async def body():
        upload_started.set()
        await asyncio.to_thread(resume_upload.wait)
        yield payload

    def upload():
        try:
            result["upload"] = asyncio.run(
                store.upload("streamed", "nested/file", body(), checksum)
            )
        except Exception as error:
            errors["upload"] = error

    def delete():
        try:
            with TestClient(create_app(tmp_path, "service-token")) as client:
                result["delete"] = client.delete(
                    "/v1/runs/streamed", headers=TOKEN_HEADERS
                )
        except Exception as error:
            errors["delete"] = error
        finally:
            delete_finished.set()

    upload_thread = threading.Thread(target=upload, daemon=True)
    delete_thread = threading.Thread(target=delete, daemon=True)
    threads = []
    try:
        upload_thread.start()
        threads.append(upload_thread)
        assert upload_started.wait(5)
        delete_thread.start()
        threads.append(delete_thread)
        assert delete_finished.wait(5)
        assert result["delete"].status_code == 204
        assert not list((tmp_path / ".upload-staging").iterdir())
    finally:
        resume_upload.set()
        for thread in threads:
            thread.join(5)

    assert all(not thread.is_alive() for thread in threads)
    assert set(errors) == {"upload"}
    assert isinstance(errors["upload"], HTTPException)
    assert errors["upload"].status_code == 410
    assert not (tmp_path / "runs" / "streamed").exists()


def test_delete_waits_for_inflight_commit_validation_before_tombstoning(
    tmp_path: Path, monkeypatch
):
    client = TestClient(create_app(tmp_path, "service-token"))
    store = ArtifactStore(tmp_path)
    payload = b'{"completedGenerations":0}'
    checksum = hashlib.sha256(payload).hexdigest()
    assert (
        client.put(
            "/v1/runs/projected/files/progress.json",
            headers={**TOKEN_HEADERS, "X-Checksum-Sha256": checksum},
            content=payload,
        ).status_code
        == 201
    )
    commit_validation_started = threading.Event()
    resume_commit_validation = threading.Event()
    delete_lock_attempted = threading.Event()
    result = {}
    errors = {}

    def blocked_parser(files):
        commit_validation_started.set()
        assert resume_commit_validation.wait(5)
        return SimpleNamespace(
            progress={"completedGenerations": 0},
            final_results=None,
            scenarios={},
            generation_finality={},
        )

    monkeypatch.setattr(server_module, "parse_run_artifacts", blocked_parser)
    _track_delete_lock_attempt(monkeypatch, delete_lock_attempted, "commit-delete")
    request = CommitRequest(
        status="in_progress",
        files=[{"path": "progress.json", "sha256": checksum, "size": len(payload)}],
    )

    def commit():
        try:
            result["commit"] = store.commit("projected", request)
        except Exception as error:
            errors["commit"] = error

    def delete():
        try:
            with TestClient(create_app(tmp_path, "service-token")) as delete_client:
                result["delete"] = delete_client.delete(
                    "/v1/runs/projected", headers=TOKEN_HEADERS
                )
        except Exception as error:
            errors["delete"] = error

    commit_thread = threading.Thread(target=commit, daemon=True)
    delete_thread = threading.Thread(target=delete, daemon=True, name="commit-delete")
    threads = []
    try:
        commit_thread.start()
        threads.append(commit_thread)
        assert commit_validation_started.wait(5)
        delete_thread.start()
        threads.append(delete_thread)
        assert delete_lock_attempted.wait(5)
    finally:
        resume_commit_validation.set()
        for thread in threads:
            thread.join(5)

    assert all(not thread.is_alive() for thread in threads)
    assert not errors
    assert result["commit"]["status"] == "in_progress"
    assert result["delete"].status_code == 204
    assert not (tmp_path / "runs" / "projected").exists()
    assert not (tmp_path / ".result-views" / "projected").exists()
    assert (
        client.get("/v1/runs/projected/summary", headers=TOKEN_HEADERS).status_code
        == 410
    )


@pytest.mark.parametrize(("error_status", "should_raise"), [(410, False), (500, True)])
def test_uploader_cancels_only_for_deleted_run(
    tmp_path: Path, monkeypatch, error_status: int, should_raise: bool
):
    output = tmp_path / "output"
    run_output = output / "upload-cancel"
    run_output.mkdir(parents=True)
    (run_output / "result.txt").write_text("result")
    (run_output / ".krkn-ai-complete").write_text('{"exitCode":0}\n')
    monkeypatch.setenv("KRKNAI_RUN_UID", "upload-cancel")
    monkeypatch.setenv("KRKNAI_OUTPUT_DIR", str(output))
    monkeypatch.setenv("KRKNAI_SERVICE_URL", "http://service")
    monkeypatch.setenv("KRKNAI_SERVICE_TOKEN", "token")
    monkeypatch.setenv("KRKNAI_UPLOAD_STATE_DIR", str(tmp_path / "state"))

    response = Response()
    response.status_code = error_status
    attempted_methods = []

    def reject_upload(method, *args, **kwargs):
        attempted_methods.append(method)
        raise HTTPError(response=response)

    monkeypatch.setattr(server_module, "_request_with_retry", reject_upload)
    if should_raise:
        with pytest.raises(HTTPError):
            upload_results()
    else:
        upload_results()
    assert attempted_methods == ["PUT"], "uploader must stop before any commit"


@pytest.mark.parametrize("completion", ["finish", "disconnect", "cancel_before_body"])
def test_delete_waits_for_stream_descriptor_to_close(
    tmp_path: Path, monkeypatch, completion: str
):
    client = TestClient(create_app(tmp_path, "service-token"))
    payload = b"read before deletion"
    checksum = hashlib.sha256(payload).hexdigest()
    assert (
        client.put(
            "/v1/runs/raw-read/files/result.txt",
            headers={**TOKEN_HEADERS, "X-Checksum-SHA256": checksum},
            content=payload,
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/v1/runs/raw-read/commit",
            headers=TOKEN_HEADERS,
            json={
                "status": "in_progress",
                "files": [
                    {"path": "result.txt", "sha256": checksum, "size": len(payload)}
                ],
            },
        ).status_code
        == 200
    )
    opened = []
    original_open = ArtifactStore.open_verified

    def record_open(store, *args, **kwargs):
        source, size = original_open(store, *args, **kwargs)
        opened.append(source)
        return source, size

    monkeypatch.setattr(ArtifactStore, "open_verified", record_open)
    route = next(
        route
        for route in client.app.routes
        if getattr(route, "path", None) == "/v1/runs/{uid}/files/{path:path}"
        and "GET" in route.methods
    )
    response = route.endpoint("raw-read", "result.txt")

    async def exercise():
        paused = asyncio.Event()
        resume = asyncio.Event()
        chunks = []

        async def send(message):
            pause_at = (
                "http.response.start"
                if completion == "cancel_before_body"
                else "http.response.body"
            )
            if message["type"] == pause_at:
                paused.set()
                await resume.wait()
                if completion == "disconnect":
                    raise OSError("client disconnected")
            if message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        async def receive():
            return {"type": "http.disconnect"}

        task = asyncio.create_task(
            response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        )
        try:
            await asyncio.wait_for(paused.wait(), 5)
            deleting = await asyncio.to_thread(
                client.delete, "/v1/runs/raw-read", headers=TOKEN_HEADERS
            )
            assert deleting.status_code == 409
            assert not opened[-1].closed
            assert any(
                (tmp_path / "runs" / "raw-read" / ".revisions").glob("*/result.txt")
            )
            assert (tmp_path / ".result-views" / "raw-read").exists()
            assert (
                client.get(
                    "/v1/runs/raw-read/files/result.txt", headers=TOKEN_HEADERS
                ).status_code
                == 410
            )
            assert (
                client.put(
                    "/v1/runs/raw-read/files/late.txt",
                    headers={**TOKEN_HEADERS, "X-Checksum-SHA256": checksum},
                    content=payload,
                ).status_code
                == 410
            )
            if completion == "cancel_before_body":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                resume.set()
                if completion == "disconnect":
                    with pytest.raises(ClientDisconnect):
                        await task
                else:
                    await task
                    assert b"".join(chunks) == payload
        finally:
            resume.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())
    assert opened[-1].closed
    assert client.delete("/v1/runs/raw-read", headers=TOKEN_HEADERS).status_code == 204
    assert not (tmp_path / "runs" / "raw-read").exists()
    assert not (tmp_path / ".result-views" / "raw-read").exists()


@pytest.mark.parametrize("stage", ["begin", "publish"])
def test_contended_upload_does_not_block_other_runs(
    tmp_path: Path, monkeypatch, stage: str
):
    store = ArtifactStore(tmp_path)
    holder = ArtifactStore(tmp_path)
    attempted = threading.Event()
    body_finished = threading.Event()
    resume = threading.Event()
    ready = threading.Event()
    loop: asyncio.AbstractEventLoop | None = None
    stopped: asyncio.Event | None = None
    original_lock = store.uid_lock

    @contextmanager
    def observe_lock(uid):
        if uid == "busy":
            attempted.set()
        with original_lock(uid):
            yield

    monkeypatch.setattr(store, "uid_lock", observe_lock)

    async def content(pause=False):
        yield b"x"
        if pause:
            body_finished.set()
            await asyncio.to_thread(resume.wait)

    def serve_loop():
        async def serve():
            nonlocal loop, stopped
            loop = asyncio.get_running_loop()
            stopped = asyncio.Event()
            ready.set()
            await stopped.wait()

        asyncio.run(serve())

    thread = threading.Thread(target=serve_loop, daemon=True)
    futures = []
    thread.start()
    try:
        assert ready.wait(5)
        assert loop is not None
        checksum = hashlib.sha256(b"x").hexdigest()
        if stage == "publish":
            busy = asyncio.run_coroutine_threadsafe(
                store.upload("busy", "result.txt", content(True), checksum), loop
            )
            futures.append(busy)
            assert body_finished.wait(5)
        with holder.uid_lock("busy"):
            attempted.clear()
            if stage == "begin":
                busy = asyncio.run_coroutine_threadsafe(
                    store.upload("busy", "result.txt", content(), checksum), loop
                )
                futures.append(busy)
            else:
                resume.set()
            assert attempted.wait(5)
            other = asyncio.run_coroutine_threadsafe(
                store.upload("other", "result.txt", content(), checksum), loop
            )
            futures.append(other)
            assert other.result(timeout=5) == 1
            assert any(
                staged.read_bytes() == b"x"
                for staged in (tmp_path / ".upload-staging").glob(
                    f"{hashlib.sha256(b'other').hexdigest()}-*"
                )
            )
            assert not busy.done()
    finally:
        resume.set()
        try:
            for future in futures:
                future.result(timeout=5)
        finally:
            if loop is not None and stopped is not None:
                loop.call_soon_threadsafe(stopped.set)
            thread.join(5)
    assert not thread.is_alive()
    assert any(
        staged.read_bytes() == b"x"
        for staged in (tmp_path / ".upload-staging").glob(
            f"{hashlib.sha256(b'busy').hexdigest()}-*"
        )
    )
