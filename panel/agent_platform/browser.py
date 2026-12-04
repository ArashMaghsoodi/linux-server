import base64
import ipaddress
import logging
import os
import re
import select
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


MAX_PAGE_TEXT = 12000
MAX_SCREENSHOT_BYTES = 2 * 1024 * 1024
ALLOWED_CLICK_ROLES = {"button", "link", "checkbox", "radio", "tab", "menuitem"}
LOGGER = logging.getLogger(__name__)


class BrowserToolError(RuntimeError):
    pass


def normalize_browser_host(value):
    if not isinstance(value, str) or not value.strip():
        raise BrowserToolError("Invalid browser host configuration")
    try:
        host = value.strip().rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError as error:
        raise BrowserToolError("Invalid browser host configuration") from error
    if len(host) > 253:
        raise BrowserToolError("Invalid browser host configuration")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        domain_pattern = (
            r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
            r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*"
        )
        if re.fullmatch(domain_pattern, host):
            return host
        raise BrowserToolError("Invalid browser host configuration")
    raise BrowserToolError("Browser host allowlist entries must be domain names")


def get_browser_allowed_hosts():
    value = os.environ.get("AGENT_BROWSER_ALLOWED_HOSTS", "")
    hosts = {normalize_browser_host(host) for host in value.split(",") if host.strip()}
    return hosts


def _resolve_public_address(host, port, resolver=None):
    resolver = resolver or socket.getaddrinfo
    try:
        records = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise BrowserToolError("Browser destination could not be resolved") from error
    addresses = set()
    for record in records:
        if not isinstance(record, tuple) or len(record) <= 4 or not record[4]:
            raise BrowserToolError("Browser DNS returned an invalid address")
        sockaddr = record[4]
        if not isinstance(sockaddr, tuple) or not sockaddr or not isinstance(sockaddr[0], str):
            raise BrowserToolError("Browser DNS returned an invalid address")
        try:
            address = ipaddress.ip_address(sockaddr[0])
        except ValueError as error:
            raise BrowserToolError("Browser DNS returned an invalid address") from error
        if not address.is_global:
            raise BrowserToolError("Browser destination must resolve only to public addresses")
        addresses.add(str(address))
    if not addresses:
        raise BrowserToolError("Browser destination must resolve only to public addresses")
    return sorted(addresses)[0]


def validate_browser_url(url, allowed_hosts=None, resolver=None):
    if not isinstance(url, str) or not url or len(url) > 2048:
        raise BrowserToolError("Browser URL is invalid")
    hosts = get_browser_allowed_hosts() if allowed_hosts is None else {
        normalize_browser_host(host) for host in allowed_hosts
    }
    if not hosts:
        raise BrowserToolError("Browser use is not configured with any allowed hosts")
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise BrowserToolError("Browser URL is invalid") from error
    if (
        parsed.scheme.lower() != "https"
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise BrowserToolError("Browser URLs must use HTTPS on the standard port")
    host = normalize_browser_host(hostname)
    if host not in hosts:
        raise BrowserToolError("Browser destination is not allowlisted")
    _resolve_public_address(host, 443, resolver)
    return url


class _RestrictedConnectHandler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        return

    def do_CONNECT(self):
        try:
            host, port_text = self.path.rsplit(":", 1)
            host = normalize_browser_host(host.strip("[]"))
            port = int(port_text)
            if port != 443 or host not in self.server.allowed_hosts:
                raise BrowserToolError("Browser destination is not allowlisted")
            address = _resolve_public_address(host, port)
            upstream = socket.create_connection((address, port), timeout=10)
        except (ValueError, OSError, BrowserToolError):
            self.send_error(403, "Browser destination blocked")
            return

        self.send_response(200, "Connection Established")
        self.end_headers()
        self.connection.settimeout(30)
        upstream.settimeout(30)
        sockets = (self.connection, upstream)
        try:
            while True:
                readable, _, exceptional = select.select(sockets, (), sockets, 30)
                if exceptional or not readable:
                    break
                for source in readable:
                    data = source.recv(65536)
                    if not data:
                        return
                    destination = upstream if source is self.connection else self.connection
                    destination.sendall(data)
        except OSError:
            return
        finally:
            upstream.close()


class _RestrictedConnectProxy:
    def __init__(self, allowed_hosts):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _RestrictedConnectHandler)
        self.server.allowed_hosts = set(allowed_hosts)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class BrowserSession:
    def __init__(self, allowed_hosts=None):
        self.allowed_hosts = get_browser_allowed_hosts() if allowed_hosts is None else {
            normalize_browser_host(host) for host in allowed_hosts
        }
        if not self.allowed_hosts:
            raise BrowserToolError("Browser use is not configured with any allowed hosts")
        self.proxy = _RestrictedConnectProxy(self.allowed_hosts)
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        try:
            from playwright.sync_api import sync_playwright

            self.playwright = sync_playwright().start()
            self.browser = self.playwright.chromium.launch(
                headless=True,
                proxy={"server": self.proxy.url, "bypass": ""},
            )
            self.context = self.browser.new_context(
                accept_downloads=False,
                ignore_https_errors=False,
                java_script_enabled=True,
                viewport={"width": 1280, "height": 720},
            )
            self.page = self.context.new_page()
        except ModuleNotFoundError as error:
            self.close()
            raise BrowserToolError(
                "Browser automation is unavailable; install the configured Playwright runtime"
            ) from error
        except Exception as error:
            self.close()
            raise BrowserToolError("The isolated browser could not be started") from error

    def allow_hosts(self, hosts):
        normalized = {normalize_browser_host(host) for host in hosts}
        self.allowed_hosts.update(normalized)
        self.proxy.server.allowed_hosts = set(self.allowed_hosts)

    def navigate(self, url):
        url = validate_browser_url(url, self.allowed_hosts)
        try:
            self.page.goto(url, wait_until="domcontentloaded", timeout=15000)
        except Exception as error:
            raise BrowserToolError("Browser navigation failed or timed out") from error
        return self.inspect()

    def inspect(self):
        try:
            title = self.page.title()
            text = self.page.locator("body").inner_text(timeout=5000)
        except Exception as error:
            raise BrowserToolError("Browser page could not be inspected") from error
        return {
            "url": self.page.url[:2048],
            "title": title[:300],
            "text": text[:MAX_PAGE_TEXT],
        }

    def click(self, role, name):
        if role not in ALLOWED_CLICK_ROLES:
            raise BrowserToolError("Browser click role is not permitted")
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise BrowserToolError("Browser click name must contain 1 to 200 characters")
        try:
            self.page.get_by_role(role, name=name.strip(), exact=True).click(timeout=5000)
        except Exception as error:
            raise BrowserToolError("Browser could not click the requested accessible element") from error
        return self.inspect()

    def fill(self, label, value):
        if not isinstance(label, str) or not label.strip() or len(label) > 200:
            raise BrowserToolError("Browser field label must contain 1 to 200 characters")
        if not isinstance(value, str) or len(value) > 1000:
            raise BrowserToolError("Browser field value must contain at most 1,000 characters")
        try:
            self.page.get_by_label(label.strip(), exact=True).fill(value, timeout=5000)
        except Exception as error:
            raise BrowserToolError("Browser could not fill the requested labeled field") from error
        return self.inspect()

    def screenshot(self):
        try:
            image = self.page.screenshot(
                type="jpeg",
                quality=60,
                full_page=False,
                timeout=5000,
            )
        except Exception as error:
            raise BrowserToolError("Browser screenshot capture failed") from error
        if not image or len(image) > MAX_SCREENSHOT_BYTES:
            raise BrowserToolError("Browser screenshot exceeded the size limit")
        return {
            "name": "Agent browser screenshot.jpg",
            "type": "image",
            "data": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"),
        }

    def close(self):
        for resource in (self.context, self.browser, self.playwright):
            if resource is not None:
                try:
                    resource.close() if resource is not self.playwright else resource.stop()
                except Exception:
                    LOGGER.exception("Failed to close an isolated browser resource")
        self.context = None
        self.browser = None
        self.playwright = None
        if self.proxy is not None:
            try:
                self.proxy.close()
            except OSError:
                LOGGER.exception("Failed to close the restricted browser proxy")
            self.proxy = None
