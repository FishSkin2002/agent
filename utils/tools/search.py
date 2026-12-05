from ..retry import RetryError


SEARCH_RETRY_INSTRUCTION = (
    "遇到临时网络故障、限流、可恢复的配额不足或服务繁忙时，运行时会沿用同一组参数自动重试。"
    "收到重试耗尽或永久错误时，改用其他可用来源或说明检索失败。"
)


class SearchError(RetryError):
    """搜索服务未能执行请求。"""
