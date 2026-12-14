"""Web search for the Search action, backed by Zhipu's Web Search API.

API reference: https://docs.bigmodel.cn/api-reference/工具-api/网络搜索
(POST /api/paas/v4/web_search, Bearer auth with a BigModel API key).

The handler calls run_search(); its observation (query + trimmed results) is
added to the next step's Screen Info, so the model reads the results the same
way it reads current_app or last_action_error.
"""

import os
from dataclasses import dataclass, field
from typing import Any

import requests

from phone_agent.config.i18n import get_message

ZHIPU_WEB_SEARCH_URL = "https://open.bigmodel.cn/api/paas/v4/web_search"

# search_std: 智谱基础版, search_pro: 智谱高阶版, search_pro_sogou: 搜狗, search_pro_quark: 夸克
SEARCH_ENGINES = ("search_std", "search_pro", "search_pro_sogou", "search_pro_quark")

# The API rejects longer queries (search_query maxLength 70).
MAX_QUERY_CHARS = 70


@dataclass
class SearchConfig:
    """Settings for the Search action.

    Args:
        api_key: BigModel API key. Defaults to the ZHIPU_API_KEY environment
            variable; without a key the Search action reports an error to the
            model instead of searching.
        engine: One of SEARCH_ENGINES.
        count: Results shown to the model per search.
        content_chars: Each result's summary is cut to this many characters,
            since results stay in the conversation history.
        timeout: HTTP timeout in seconds.
    """

    api_key: str | None = field(default_factory=lambda: os.getenv("ZHIPU_API_KEY") or None)
    engine: str = field(
        default_factory=lambda: os.getenv("PHONE_AGENT_SEARCH_ENGINE", "search_std")
    )
    count: int = 5
    content_chars: int = 300
    timeout: float = 15.0
    url: str = ZHIPU_WEB_SEARCH_URL

    def __post_init__(self):
        if self.engine not in SEARCH_ENGINES:
            raise ValueError(
                f"Unknown search engine {self.engine!r}; choose one of {', '.join(SEARCH_ENGINES)}"
            )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


class WebSearchError(Exception):
    """The search request failed (network, auth, quota, or API error)."""


def web_search(query: str, config: SearchConfig) -> list[dict[str, str]]:
    """Search the web and return trimmed results.

    Each result has title, source, date and content (whichever the API gave).

    Raises:
        WebSearchError: The request failed or the API returned an error.
    """
    # search_pro_sogou only accepts count 10/20/30/40/50; trim afterwards.
    api_count = 10 if config.engine == "search_pro_sogou" else config.count
    payload = {
        "search_query": query[:MAX_QUERY_CHARS],
        "search_engine": config.engine,
        "search_intent": False,
        "count": api_count,
        "content_size": "medium",
    }
    try:
        resp = requests.post(
            config.url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            json=payload,
            timeout=config.timeout,
        )
    except requests.RequestException as e:
        raise WebSearchError(f"{type(e).__name__}: {e}") from e

    try:
        data = resp.json()
    except ValueError:
        data = None

    error = data.get("error") if isinstance(data, dict) else None
    if resp.status_code != 200 or not isinstance(data, dict) or error:
        if isinstance(error, dict):
            detail = f"{error.get('code')}: {error.get('message')}"
        else:
            detail = resp.text[:200]
        raise WebSearchError(f"HTTP {resp.status_code}, {detail}")

    results = []
    for item in (data.get("search_result") or [])[: config.count]:
        content = " ".join(str(item.get("content") or "").split())
        if len(content) > config.content_chars:
            content = content[: config.content_chars] + "…"
        result = {
            "title": item.get("title"),
            "source": item.get("media"),
            "date": item.get("publish_date"),
            "content": content,
        }
        results.append({k: v for k, v in result.items() if v})
    return results


def run_search(
    query: str, config: SearchConfig, lang: str = "cn", verbose: bool = True
) -> tuple[str | None, dict[str, Any] | None]:
    """Run the Search action.

    Returns:
        (error, observation): error is a message for the model in `lang`, or
        None on success; observation holds the keys to add to the next step's
        Screen Info (None when the search failed).
    """
    if not config.enabled:
        return get_message("err_search_no_key", lang), None

    query = query.strip()
    try:
        results = web_search(query, config)
    except WebSearchError as e:
        if verbose:
            print(f"🔎 Search failed: {e}")
        detail = str(e).rstrip("。.")  # API messages often end with their own period
        return get_message("err_search_failed", lang).format(detail=detail), None

    if verbose:
        print(f"🔎 Search {query!r}: {len(results)} results")
        for r in results:
            print(f"   - {r.get('title', '')} ({r.get('source', '')})")

    observation: dict[str, Any] = {"search_query": query, "search_results": results}
    if not results:
        observation["search_note"] = get_message("search_no_results", lang)
    return None, observation
