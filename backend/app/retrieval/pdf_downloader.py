
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx


@dataclass(frozen=True)
class PDFDownloadResult:
    success: bool
    content: bytes | None = None
    source_url: str | None = None
    error: str | None = None


class PDFDownloader:
    """
    Downloads PDFs only from trusted academic hosts.

    Security controls:
    - HTTPS only
    - Explicit host allowlist
    - Public IP resolution check
    - Redirects disabled
    - Maximum response size
    - Request timeout
    - PDF signature validation
    """

    DEFAULT_ALLOWED_HOSTS = frozenset({
        "arxiv.org",
        "export.arxiv.org",
        "www.arxiv.org",
        "pdfs.semanticscholar.org",
        "www.semanticscholar.org",
    })

    def __init__(
        self,
        timeout: float = 15.0,
        max_bytes: int = 15 * 1024 * 1024,
        allowed_hosts: set[str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.allowed_hosts = (
            frozenset(allowed_hosts)
            if allowed_hosts is not None
            else self.DEFAULT_ALLOWED_HOSTS
        )
        self.transport = transport

    def _validate_url(self, url: str) -> str | None:
        try:
            parsed = urlsplit(url)

            if parsed.scheme != "https":
                return "Only HTTPS PDF URLs are allowed."

            if parsed.username or parsed.password:
                return "URL credentials are not allowed."

            host = parsed.hostname

            if not host:
                return "URL has no hostname."

            host = host.lower().rstrip(".")

            if not host.isascii():
                return "Internationalized hostnames are not allowed."

            if host not in self.allowed_hosts:
                return f"Untrusted PDF host: {host}"

            if parsed.port not in (None, 443):
                return "Non-standard HTTPS ports are not allowed."

            addresses = socket.getaddrinfo(
                host,
                443,
                type=socket.SOCK_STREAM,
            )

            if not addresses:
                return "PDF host could not be resolved."

            for address in addresses:
                ip = ipaddress.ip_address(address[4][0])

                if not ip.is_global:
                    return "PDF host resolved to a non-public IP."

            return None

        except (ValueError, OSError) as exc:
            return f"Invalid or unresolved PDF URL: {exc}"

    async def download(
        self,
        url: str | None,
    ) -> PDFDownloadResult:

        if not url:
            return PDFDownloadResult(
                success=False,
                error="Paper has no PDF URL.",
            )

        validation_error = self._validate_url(url)

        if validation_error:
            return PDFDownloadResult(
                success=False,
                source_url=url,
                error=validation_error,
            )

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
                trust_env=False,
                transport=self.transport,
                headers={
                    "User-Agent": (
                        "ResearchX-AI/0.5 "
                        "(academic evidence extraction)"
                    ),
                    "Accept": "application/pdf",
                    "Accept-Encoding": "identity",
                },
            ) as client:

                async with client.stream("GET", url) as response:

                    if response.is_redirect:
                        return PDFDownloadResult(
                            success=False,
                            source_url=url,
                            error=(
                                "PDF redirect rejected: "
                                f"HTTP {response.status_code}"
                            ),
                        )

                    if response.status_code != 200:
                        return PDFDownloadResult(
                            success=False,
                            source_url=url,
                            error=(
                                "PDF download returned "
                                f"HTTP {response.status_code}"
                            ),
                        )

                    content_encoding = response.headers.get(
                        "content-encoding", "identity"
                    ).lower()

                    if content_encoding not in ("", "identity"):
                        return PDFDownloadResult(
                            success=False,
                            source_url=url,
                            error="Encoded PDF responses are not accepted.",
                        )

                    declared_size = response.headers.get(
                        "content-length"
                    )

                    if declared_size:
                        try:
                            if int(declared_size) > self.max_bytes:
                                return PDFDownloadResult(
                                    success=False,
                                    source_url=url,
                                    error="PDF exceeds maximum size.",
                                )
                        except ValueError:
                            return PDFDownloadResult(
                                success=False,
                                source_url=url,
                                error="Invalid content length.",
                            )

                    buffer = bytearray()

                    # MockTransport and other buffered responses may
                    # already have consumed their response stream.
                    if response.is_stream_consumed:
                        content = response.content

                        if len(content) > self.max_bytes:
                            return PDFDownloadResult(
                                success=False,
                                source_url=url,
                                error="PDF exceeds maximum size.",
                            )

                        buffer.extend(content)

                    else:
                        # Real network responses are processed in
                        # bounded chunks to avoid loading large files.
                        async for chunk in response.aiter_raw():

                            if len(buffer) + len(chunk) > self.max_bytes:
                                return PDFDownloadResult(
                                    success=False,
                                    source_url=url,
                                    error="PDF exceeds maximum size.",
                                )

                            buffer.extend(chunk)

                    content = bytes(buffer)

                    if not content.lstrip().startswith(b"%PDF-"):
                        return PDFDownloadResult(
                            success=False,
                            source_url=url,
                            error="Response is not a valid PDF signature.",
                        )

                    return PDFDownloadResult(
                        success=True,
                        content=content,
                        source_url=url,
                    )

        except httpx.TimeoutException:
            return PDFDownloadResult(
                success=False,
                source_url=url,
                error="PDF download timed out.",
            )

        except httpx.HTTPError as exc:
            return PDFDownloadResult(
                success=False,
                source_url=url,
                error=f"PDF download failed: {exc}",
            )
