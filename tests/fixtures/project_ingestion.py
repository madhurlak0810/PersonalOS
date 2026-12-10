"""A sandboxed folder of project write-ups, the production read path, and a fake GitHub.

`ingestor` wires `build_project_ingestor` exactly as the CLI and API do -- the
policy engine, the MCP adapter, the files server confined to one allowed root
and auditing every refused path to `audit_events` -- over a SQLite database,
so a test exercises the real list and read path and the real sync. With
`readmes`, the read-only GitHub server is registered too, over an HTTP
transport that serves those READMEs and nothing else.
"""

import base64
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx

from mcp_servers.files.sandbox import PathSandbox
from mcp_servers.files.server import FilesMCPServer
from mcp_servers.github.server import GitHubMCPServer
from personalos.bootstrap import build_path_denial_audit, build_project_ingestor, build_tool_gateway
from personalos.mcp.manager import MCPServerManager
from personalos.models.embedding import HashingEmbedder
from personalos.policy import default_policy_engine
from personalos.retrieval.project_ingestion import ProjectIngestor
from personalos.tools.gateway import ToolGateway
from tests.fixtures.evidence_ingestion import CountingEmbedder

FIXTURE_PROJECTS = Path(__file__).parent / "projects"


def allowed_root(tmp_path: Path) -> Path:
    """An allowed root holding `projects/` (the fixture write-ups), with a sibling outside it."""
    root = tmp_path / "job-search"
    root.mkdir(parents=True)
    shutil.copytree(FIXTURE_PROJECTS, root / "projects")
    (tmp_path / "outside").mkdir()
    return root


def github_transport(readmes: Mapping[str, str], requests: list[httpx.Request]):
    """GitHub's README endpoint for `readmes` (`owner/name` -> text); 404 for anything else."""

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        prefix = "/repos/"
        path = request.url.path
        if request.url.host != "api.github.com" or not path.startswith(prefix):
            return httpx.Response(404)
        repo = path[len(prefix) :].removesuffix("/readme")
        text = readmes.get(repo)
        if text is None or not path.endswith("/readme"):
            return httpx.Response(404, json={"message": "Not Found"})
        body = {
            "name": "README.md",
            "path": "README.md",
            "encoding": "base64",
            "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
            "html_url": f"https://github.com/{repo}/blob/main/README.md",
        }
        return httpx.Response(200, content=json.dumps(body).encode())

    return httpx.MockTransport(handle)


class Wiring:
    """The ingestor and what it was built over, for tests to inspect."""

    def __init__(
        self,
        root: Path,
        factory: Callable[[], Any],
        *,
        embedder: HashingEmbedder | None = None,
        readmes: Mapping[str, str] | None = None,
    ):
        self.manager = MCPServerManager()
        self.manager.register_server(
            FilesMCPServer(PathSandbox([root]), denial_sink=build_path_denial_audit(factory))
        )
        self.github_requests: list[httpx.Request] = []
        if readmes is not None:
            transport = github_transport(readmes, self.github_requests)
            self.manager.register_server(
                GitHubMCPServer(client_factory=lambda: httpx.AsyncClient(transport=transport))
            )
        self.policy = default_policy_engine()
        self.gateway: ToolGateway = build_tool_gateway(manager=self.manager, policy=self.policy)
        self.embedder = embedder or CountingEmbedder()
        self.ingestor: ProjectIngestor = build_project_ingestor(
            factory,
            gateway=self.gateway,
            embedder=self.embedder,
            github_enabled=readmes is not None,
        )


def ingestor(root: Path, factory: Callable[[], Any], **kwargs: Any) -> ProjectIngestor:
    """The production project ingestor, confined to `root`, over `factory`'s database."""
    return Wiring(root, factory, **kwargs).ingestor
