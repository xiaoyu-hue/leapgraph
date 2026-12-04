"""可插拔大模型客户端：OpenAI 兼容协议，纯标准库实现。

安全约束：
- key / base_url 从环境变量读取，实例化时才读（便于测试与运行时切换）。
- **不内置任何默认端点**：未显式配置时直接失败，避免把用户的概念与文本
  在不知情的情况下发往第三方中转服务。
- 任何异常路径都不回显 key；日志只打印状态码与重试次数。
- 不绑定单一供应商：用户可换任意 OpenAI 兼容端点。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


# 只保留模型名的默认值（不含任何网络地址）。端点必须由用户显式提供。
DEFAULT_MODEL = "deepseek-v4.1-flash-free"
ENV_KEY = "LEAPGRAPH_MIND_KEY"
ENV_KEY_LEGACY = "HMS_KEY"  # 兼容原型阶段用的变量名
ENV_BASE_URL = "LEAPGRAPH_MIND_BASE_URL"
ENV_MODEL = "LEAPGRAPH_MIND_MODEL"


@dataclass
class LLMConfig:
    """ LLM 配置。默认从环境变量读取，可显式传入覆盖。

    base_url 没有默认值：v0.8.1 起必须显式指定，否则 from_env() 与
    LLMClient 都会拒绝启动。这是为了避免默认把内容发往第三方中转。
    """
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout: int = 90
    max_retries: int = 6

    def __post_init__(self) -> None:
        if not self.base_url:
            self.base_url = os.environ.get(ENV_BASE_URL, "")
        if not self.model:
            self.model = os.environ.get(ENV_MODEL, DEFAULT_MODEL)
        if not self.api_key:
            self.api_key = os.environ.get(ENV_KEY) or os.environ.get(ENV_KEY_LEGACY, "")

    @classmethod
    def from_env(cls) -> "LLMConfig":
        cfg = cls()
        if not cfg.api_key:
            raise RuntimeError(
                f"缺少大模型密钥：请设置环境变量 {ENV_KEY}（或兼容的 {ENV_KEY_LEGACY}）"
            )
        if not cfg.base_url:
            raise RuntimeError(
                f"缺少大模型服务端点：请设置环境变量 {ENV_BASE_URL}。\n"
                "LeapGraph 不内置默认端点，也不会把内容发往任何第三方服务。"
            )
        return cfg

    def masked_key(self) -> str:
        """返回脱敏后的 key，仅用于日志展示。"""
        if len(self.api_key) <= 8:
            return "***"
        return self.api_key[:4] + "***" + self.api_key[-4:]


class LLMClient:
    """带退避重试的大模型客户端。不缓存结果（缓存由 cache 模块负责）。"""

    def __init__(self, cfg: LLMConfig, verbose: bool = False):
        if not cfg.api_key:
            raise RuntimeError("LLMConfig 缺少 api_key")
        if not cfg.base_url:
            raise RuntimeError(
                "LLMConfig 缺少 base_url：请显式指定 OpenAI 兼容端点"
                f"（环境变量 {ENV_BASE_URL}，通常以 /v1 结尾）"
            )
        self.cfg = cfg
        self.verbose = verbose
        self.calls = 0
        # 编排器会在独立调用上并发，计数与请求都需线程安全。
        self._lock = threading.Lock()

    def ask(self, prompt: str, max_tokens: int = 600) -> str:
        """发一次 chat 请求，带退避重试。返回文本或抛 RuntimeError。

        异常信息只含状态码与阶段，绝不包含 key 或响应体原文。
        """
        payload = json.dumps({
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }, ensure_ascii=False).encode("utf-8")
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"

        last_code = "?"
        for attempt in range(self.cfg.max_retries):
            try:
                body, code = self._request(url, payload)
                last_code = code
                if code == "200":
                    with self._lock:
                        self.calls += 1
                    try:
                        content = json.loads(body)["choices"][0]["message"]["content"]
                        return str(content).strip()
                    except (ValueError, KeyError, IndexError) as exc:
                        raise RuntimeError(f"解析大模型响应失败：{type(exc).__name__}") from exc
                wait = 20 if "upstream_busy" in body else (8 + attempt * 6)
                if self.verbose:
                    print(f"    [LLM {code}] 重试 {attempt + 1}/{self.cfg.max_retries}，等待 {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
            except (urllib.error.URLError, OSError, subprocess.SubprocessError):
                last_code = "NETWORK"
                wait = 8 + attempt * 6
                if self.verbose:
                    print(f"    [LLM 网络错误] 重试 {attempt + 1}/{self.cfg.max_retries}，等待 {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)

        raise RuntimeError(f"大模型调用失败（重试耗尽，最后状态码 {last_code}）")

    def _request(self, url: str, payload: bytes) -> tuple[str, str]:
        """用 urllib 发请求；返回 (响应体, 状态码)。"""
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.cfg.api_key}",
                "Content-Type": "application/json",
                # 部分 OpenAI 兼容中转的 WAF 会拦截 Python-urllib 默认 UA（实测 403），
                # 显式设置 UA 可绕过该拦截；用户可按需改。
                "User-Agent": "curl/8.5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                return resp.read().decode("utf-8", "replace"), str(resp.status)
        except urllib.error.HTTPError as exc:
            # 只读状态码，不把 body 带回异常（可能含敏感信息或超长）
            return "", str(exc.code)
