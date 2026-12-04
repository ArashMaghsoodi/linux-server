import os
from urllib.parse import urlsplit

import requests


BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
MAX_QUERY_LENGTH = 400
MAX_RESULTS = 5
MAX_TITLE_LENGTH = 200
MAX_URL_LENGTH = 2048
MAX_SNIPPET_LENGTH = 1000


class WebSearchError(RuntimeError):
    pass


def _public_result_url(value):
    if not isinstance(value, str) or len(value) > MAX_URL_LENGTH:
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "https"
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
        )
    except ValueError:
        return False


def search_web(query, count=3):
    if not isinstance(query, str) or not query.strip() or len(query.strip()) > MAX_QUERY_LENGTH:
        raise WebSearchError("Search query must contain 1 to 400 characters")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_RESULTS:
        raise WebSearchError("Search result count must be between 1 and 5")

    api_key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if not api_key:
        raise WebSearchError("Web search is not configured")

    response = None
    try:
        response = requests.get(
            BRAVE_SEARCH_URL,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
            params={"q": query.strip(), "count": count},
            timeout=(3, 10),
            allow_redirects=False,
        )
        if not response.ok:
            raise WebSearchError(f"Web search returned HTTP {response.status_code}")
        data = response.json()
    except requests.RequestException as error:
        raise WebSearchError("Web search request failed") from error
    except ValueError as error:
        raise WebSearchError("Web search returned invalid data") from error
    finally:
        if response is not None:
            response.close()

    web_data = data.get("web") if isinstance(data, dict) else None
    web_results = web_data.get("results") if isinstance(web_data, dict) else None
    if not isinstance(web_results, list):
        raise WebSearchError("Web search returned an unexpected response")

    results = []
    for item in web_results:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        url = item.get("url")
        snippet = item.get("description", "")
        if (
            not isinstance(title, str)
            or not isinstance(snippet, str)
            or not _public_result_url(url)
        ):
            continue
        results.append({
            "title": title[:MAX_TITLE_LENGTH],
            "url": url,
            "snippet": snippet[:MAX_SNIPPET_LENGTH],
        })
        if len(results) >= count:
            break
    return results
