RETRYABLE_HTTP_STATUSES = frozenset({408, 500, 502, 503, 504})

SEARCH_RETRY_INSTRUCTION = (
    "遇到网络故障时优先重试原检索，运行时会沿用同一组参数自动重试。"
    "收到重试耗尽、调用限制或配额错误时，改用其他可用来源或说明检索失败。"
)


class SearchError(Exception):
    """记录搜索失败是否适合用原参数重试。"""

    def __init__(
        self, message: str, *, retryable: bool = False, kind: str = "other", http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind
        self.http_status = http_status
