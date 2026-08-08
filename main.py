"""
LLM prompt cache 保活插件 — PromptCacheKeepalivePlugin

在 AstrBot 空闲时自动发送轻量 probe 请求，保持 LLM provider 端 prompt cache 温暖，
避免用户回来时因缓存过期而触发昂贵的冷启动重建。

用法:
  /keepalive on          — 开启保活
  /keepalive off         — 关闭保活
  /keepalive status      — 查看当前状态
  /keepalive arm         — 手动上报当前会话的前缀给保活服务

配置（AstrBot WebUI 插件设置）:
  - api_base:    LLM API 地址（留空则从 AstrBot 当前会话的 provider 配置读取）
  - api_key:     API Key（留空则从 AstrBot 当前会话的 provider 配置读取）
  - model:       模型名（留空则从 AstrBot 当前会话的 provider 配置读取）
  - ttl_seconds: 缓存 TTL，默认 300
  - idle_timeout: 空闲超时（秒），默认 3600

设计:
  方案 A（精进版）— 自动通过 on_llm_request/on_llm_response 钩子捕获前缀，
  用户也可手动 /keepalive arm 上报。Probe 默认复用 AstrBot 当前会话的 provider 配置。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from astrbot.api import AstrBotConfig, star
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.provider import LLMResponse, ProviderRequest

from prompt_cache_keepalive import (
    ChatConfig,
    Message,
    ProbeResult,
    PromptCacheKeepaliveCandidate,
    PromptCacheKeepaliveService,
)

logger = logging.getLogger(__name__)

# 每个会话最多保留的最近请求上下文数
_MAX_CACHED_CONTEXTS = 5

# 预设的 probe 消息（轻量级，不触发工具调用）
_PROBE_MESSAGE_TEXT = "prompt-cache-keepalive probe; reply with a single token."


@star.register(
    name="prompt_cache_keepalive",
    desc="LLM prompt cache 保活插件。在空闲时自动发送轻量 probe 请求，保持 provider 端缓存温暖。",
    author="cxk1993",
    version="0.1.0",
)
class KeepalivePlugin(star.Star):
    def __init__(self, context: star.Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self._svc: PromptCacheKeepaliveService | None = None
        # session_id -> {contexts, system_prompt, model, timestamp}
        self._pending_contexts: dict[str, dict[str, Any]] = {}

    # ── 生命周期 ──────────────────────────────────────────────

    async def initialize(self) -> None:
        """插件初始化：创建保活服务。"""
        self._svc = PromptCacheKeepaliveService(probe_fn=self._probe_fn)
        logger.info("prompt_cache_keepalive plugin initialized")

    async def terminate(self) -> None:
        """插件卸载：停止保活服务。"""
        if self._svc:
            await self._svc.close()
            self._svc = None
        logger.info("prompt_cache_keepalive plugin terminated")

    # ── LLM 生命周期钩子 ──────────────────────────────────────

    @filter.on_llm_request()
    async def _on_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """捕获 LLM 请求上下文，用于后续构建保活候选。"""
        session_id = self._get_session_id(event)
        self._pending_contexts[session_id] = {
            "contexts": list(req.contexts or []),
            "system_prompt": req.system_prompt or "",
            "model": req.model or "",
            "timestamp": time.time(),
        }
        # 限制缓存大小
        if len(self._pending_contexts) > _MAX_CACHED_CONTEXTS:
            oldest = min(
                self._pending_contexts.keys(),
                key=lambda k: self._pending_contexts[k]["timestamp"],
            )
            self._pending_contexts.pop(oldest, None)

    @filter.on_llm_response()
    async def _on_llm_response(
        self, event: AstrMessageEvent, response: LLMResponse
    ) -> None:
        """LLM 成功响应后，将请求上下文注册为保活候选。"""
        if self._svc is None:
            return
        session_id = self._get_session_id(event)
        ctx = self._pending_contexts.pop(session_id, None)
        if ctx is None:
            return
        # 只捕获成功的响应（非错误）
        if response.role == "err":
            return
        # 调用 renew() 重置空闲计时
        self._svc.renew(session_id)
        # 如果保活未开启，不构建候选
        if not self._svc.is_enabled(session_id):
            return
        # 构建保活候选
        messages = self._build_messages(ctx)
        if not messages:
            return
        candidate = PromptCacheKeepaliveCandidate(
            session_key=session_id,
            provider_id="astrbot",
            model=ctx["model"],
            messages=tuple(messages),
            tools=(),
            config=ChatConfig(model=ctx["model"]),
        )
        self._svc.record_candidate(candidate)

    # ── 命令处理器 ────────────────────────────────────────────

    @filter.command("keepalive")
    async def _cmd_keepalive(
        self, event: AstrMessageEvent, subcmd: str = "status"
    ) -> None:
        """保活命令组。"""
        if self._svc is None:
            yield event.plain_result("⚠️ 保活插件未初始化")
            return

        session_id = self._get_session_id(event)

        if subcmd == "on":
            ttl = self.config.get("ttl_seconds", 300)
            idle = self.config.get("idle_timeout", 3600)
            try:
                ttl = int(ttl) if ttl else 300
                idle = int(idle) if idle else 3600
            except (ValueError, TypeError):
                ttl, idle = 300, 3600
            await self._svc.set_enabled(
                session_id,
                enabled=True,
                ttl_seconds=max(300, min(86400, ttl)),
                idle_timeout_seconds=max(300, min(86400, idle)),
            )
            yield event.plain_result(
                "✅ 缓存保活已开启\n"
                "📌 发送 /keepalive arm 手动上报当前会话前缀，"
                "或等待下次 LLM 对话自动捕获"
            )

        elif subcmd == "off":
            await self._svc.set_enabled(session_id, enabled=False)
            yield event.plain_result("🛑 缓存保活已关闭")

        elif subcmd == "status":
            st = self._svc.status(session_id)
            lines = [
                f"📊 保活状态: {st['state']}",
                f"   {'🟢' if st['enabled'] else '🔴'} 已开启: {st['enabled']}",
                f"   ⏱  TTL: {st['ttlSeconds']}s",
                f"   ⏱  间隔: {st['intervalSeconds']}s",
                f"   ⏱  空闲超时: {st['idleTimeoutSeconds']}s",
            ]
            if st.get("idleExpiresAt"):
                remaining = max(0, (st["idleExpiresAt"] / 1000) - time.time())
                lines.append(f"   ⏳ 空闲到期: {int(remaining)}s 后")
            if st.get("lastCacheHitTokens"):
                lines.append(f"   💰 上次缓存命中: {st['lastCacheHitTokens']} tokens")
            if st.get("hasSnapshot"):
                lines.append(
                    f"   📦 有前缀快照: {st.get('provider', '?')} / {st.get('model', '?')}"
                )
            if st.get("reason"):
                lines.append(f"   ℹ️  原因: {st['reason']}")
            yield event.plain_result("\n".join(lines))

        elif subcmd == "arm":
            ctx = self._pending_contexts.get(session_id)
            if not ctx:
                yield event.plain_result(
                    "⚠️ 没有可用的 LLM 请求上下文。请先发送一条消息触发 LLM 调用。"
                )
                return
            messages = self._build_messages(ctx)
            if not messages:
                yield event.plain_result("⚠️ 无法构建消息前缀。")
                return
            candidate = PromptCacheKeepaliveCandidate(
                session_key=session_id,
                provider_id="astrbot",
                model=ctx["model"],
                messages=tuple(messages),
                tools=(),
                config=ChatConfig(model=ctx["model"]),
            )
            self._svc.record_candidate(candidate)
            yield event.plain_result("✅ 已手动上报缓存前缀，保活服务开始调度 probe")

        else:
            yield event.plain_result(
                "用法:\n"
                "  /keepalive on      — 开启保活\n"
                "  /keepalive off     — 关闭保活\n"
                "  /keepalive status  — 查看状态\n"
                "  /keepalive arm     — 手动上报当前会话前缀"
            )

    # ── ProbeFn ───────────────────────────────────────────────

    async def _probe_fn(
        self, messages: list[Message], config: ChatConfig
    ) -> ProbeResult:
        """发送保活 probe 请求到 LLM provider。

        Probe 默认复用 AstrBot 当前会话的 provider 配置（从 cmd_config 读取）。
        用户也可在插件设置中单独配置 api_base / api_key / model 来覆盖。
        """
        # 从插件配置读取（优先），或从 AstrBot 全局配置读取 provider 源信息
        api_base = self._resolve_config("api_base", "")
        api_key = self._resolve_config("api_key", "")
        model = self._resolve_config("model", config.model or "")

        if not api_base or not model:
            logger.warning(
                "probe 未配置: api_base 或 model 为空。"
                "请在 AstrBot WebUI 插件设置中配置 api_base 等参数。"
            )
            return ProbeResult(ok=False, error="not_configured")

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                openai_messages = [
                    {"role": m.role, "content": m.content}
                    for m in messages
                ]
                # 添加 probe 消息
                openai_messages.append({
                    "role": "user",
                    "content": _PROBE_MESSAGE_TEXT,
                })
                payload = {
                    "model": model,
                    "messages": openai_messages,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                }
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                resp = await client.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()

                # 提取缓存命中 token 数
                usage = data.get("usage", {}) or {}
                cached = 0
                if "prompt_tokens_details" in usage:
                    cached = usage["prompt_tokens_details"].get("cached_tokens", 0) or 0
                if not cached:
                    cached = usage.get("cached_tokens", 0) or 0
                # Anthropic 格式
                if not cached:
                    cached = usage.get("cache_read_input_tokens", 0) or 0

                return ProbeResult(ok=True, cache_read_tokens=int(cached))

        except httpx.HTTPStatusError as e:
            error_msg = f"http_{e.response.status_code}"
            logger.warning(f"probe HTTP error: {error_msg}")
            # 400 = 上下文可能不兼容，500 = provider 问题，都不应重试
            return ProbeResult(ok=False, error=error_msg)
        except httpx.TimeoutException:
            logger.warning("probe 超时")
            return ProbeResult(ok=False, error="timeout")
        except httpx.RequestError as e:
            logger.warning(f"probe request error: {type(e).__name__}")
            return ProbeResult(ok=False, error="request_error")
        except Exception as e:
            logger.warning(f"probe unexpected error: {type(e).__name__}: {e}")
            return ProbeResult(ok=False, error="unexpected_error")

    # ── 辅助方法 ──────────────────────────────────────────────

    @staticmethod
    def _get_session_id(event: AstrMessageEvent) -> str:
        """获取统一会话 ID。"""
        return event.unified_msg_origin or event.session.session_id or "default"

    def _resolve_config(self, key: str, default: str = "") -> str:
        """从插件配置（优先）或 AstrBot 全局 provider source 配置中读取值。

        查找优先级:
          1. 插件 _conf_schema.json 中用户设置的值
          2. AstrBot cmd_config 中匹配的 provider source 配置
        """
        # 1. 插件专属配置
        val = self.config.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()

        # 2. 尝试从 AstrBot 全局 provider_sources 读取
        try:
            cfg = self.context.get_config()
            if isinstance(cfg, list):
                cfg = cfg[0] if cfg else {}
            provider_sources = cfg.get("provider_sources", [])
            for source in provider_sources if isinstance(provider_sources, list) else []:
                if not isinstance(source, dict):
                    continue
                # 查找第一个启用的、有 api_base 的 chat provider source
                if source.get("enable", True) is False:
                    continue
                source_type = source.get("type", "")
                if source_type not in ("openai_chat_completion", "openai", ""):
                    continue
                if key == "api_base":
                    v = source.get("api_base", "")
                    if v:
                        return str(v)
                elif key == "api_key":
                    v = source.get("key", "")
                    if v:
                        # key 可能是列表
                        if isinstance(v, list):
                            for k in v:
                                if k:
                                    return str(k)
                        return str(v)
                elif key == "model":
                    # 从第一个启用的 chat provider 中取 model
                    providers = cfg.get("provider", [])
                    if isinstance(providers, list):
                        for p in providers:
                            if isinstance(p, dict) and p.get("provider_source_id") == source.get("id", ""):
                                m = p.get("model", "")
                                if m:
                                    return str(m)
        except Exception:
            pass

        return default

    def _build_messages(self, ctx: dict[str, Any]) -> list[Message]:
        """从 ProviderRequest 上下文构建 Message 列表。"""
        messages: list[Message] = []
        # 系统提示词作为第一条消息
        if ctx["system_prompt"]:
            messages.append(Message(role="system", content=ctx["system_prompt"]))
        # 历史对话
        for msg in ctx.get("contexts", []):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    c.get("text", "")
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "text"
                ]
                content = " ".join(text_parts) if text_parts else str(content)
            messages.append(Message(role=role, content=str(content)))
        return messages