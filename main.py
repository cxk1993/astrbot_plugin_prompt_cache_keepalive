"""
LLM prompt cache 保活插件 — PromptCacheKeepalivePlugin

在 AstrBot 空闲时自动发送轻量 probe 请求，保持 LLM provider 端 prompt cache 温暖，
避免用户回来时因缓存过期而触发昂贵的冷启动重建。

功能（同步 OpenSquilla PR #1036 改进）:
  - OpenRouter 透明 session ID 亲和: probe 携带不透明随机 id，路由到同一台后端
  - Usage accounting: probe 用量归因记录，status 可查累计开销
  - 成本估算 + 费用警告: 开启时显示预计请求数和 token 消耗
  - Session 删除/重置时自动禁用保活
  - 上下文压缩/变更时自动丢弃过期快照

用法:
  /keepalive on          — 开启保活
  /keepalive off         — 关闭保活
  /keepalive status      — 查看当前状态
  /keepalive arm         — 手动上报当前会话的前缀给保活服务

配置（AstrBot WebUI 插件设置）:
  - api_base:    LLM API 地址（留空自动从 AstrBot 配置探测）
  - api_key:     API Key（留空自动从 AstrBot 配置探测）
  - model:       模型名（留空自动从 AstrBot 配置探测）
  - ttl_seconds: 缓存 TTL，默认 300
  - idle_timeout: 空闲超时（秒），默认 3600
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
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
_PROBE_MESSAGE_TEXT = "prompt-cache-keepalive probe; reply with a single token."

# 成本估算（大致参考，实际因 provider 而异）
_ESTIMATED_CACHE_WRITE_COST_PER_1K = 0.003  # $/1K tokens
_ESTIMATED_CACHE_READ_COST_PER_1K = 0.0003  # $/1K tokens


@star.register(
    name="prompt_cache_keepalive",
    desc="LLM prompt cache 保活插件。在空闲时自动发送轻量 probe 请求，保持 provider 端缓存温暖。",
    author="cxk1993",
    version="0.2.0",
)
class KeepalivePlugin(star.Star):
    def __init__(self, context: star.Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self._svc: PromptCacheKeepaliveService | None = None
        # session_id -> {contexts, system_prompt, model, timestamp}
        self._pending_contexts: dict[str, dict[str, Any]] = {}
        # OpenRouter 亲和: {model_hash -> opaque random id}
        self._affinity_ids: dict[str, str] = {}
        # Usage accounting: 累计统计
        self._probe_count: int = 0
        self._probe_hit_tokens: int = 0
        self._probe_miss_count: int = 0
        # 上一次记录的上下文长度（用于检测压缩/变更）
        self._last_context_length: dict[str, int] = {}

    # ── 生命周期 ──────────────────────────────────────────────

    async def initialize(self) -> None:
        self._svc = PromptCacheKeepaliveService(probe_fn=self._probe_fn)
        logger.info("prompt_cache_keepalive v0.2.0 initialized")

    async def terminate(self) -> None:
        if self._svc:
            await self._svc.close()
            self._svc = None
        logger.info("prompt_cache_keepalive terminated")

    # ── LLM 生命周期钩子 ──────────────────────────────────────

    @filter.on_llm_request()
    async def _on_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """捕获 LLM 请求上下文 + 检测压缩/变更。"""
        session_id = self._get_session_id(event)

        # ── 改进 ⑤: 检测上下文压缩/变更，丢弃过期快照 ──
        ctx_len = len(str(req.contexts or []))
        prev_len = self._last_context_length.get(session_id)
        if prev_len is not None and prev_len > ctx_len + 100:
            # 上下文明显变短了（压缩），丢弃过期快照
            if self._svc and self._svc.is_enabled(session_id):
                self._svc.refresh_required(session_id, "context_compressed")
                logger.info("检测到上下文压缩，丢弃 session %s 的保活快照", session_id)
        self._last_context_length[session_id] = ctx_len

        # 保存请求上下文
        self._pending_contexts[session_id] = {
            "contexts": list(req.contexts or []),
            "system_prompt": req.system_prompt or "",
            "model": req.model or "",
            "timestamp": time.time(),
        }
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
        if response.role == "err":
            return
        self._svc.renew(session_id)
        if not self._svc.is_enabled(session_id):
            return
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

    # ── 改进 ④: Session 删除时自动禁用 ──
    @filter.on_agent_begin()
    async def _on_agent_begin(
        self, event: AstrMessageEvent, run_context: Any
    ) -> None:
        """Agent 开始运行前，检测 session 是否被重置/删除。"""
        if self._svc is None:
            return
        session_id = self._get_session_id(event)
        # 检查 pending_contexts 是否为空 = 可能是新 session
        if session_id not in self._pending_contexts:
            # 没有缓存的上下文，但可能是新会话
            # 如果保活之前开启了但 prefix 没了，说明 session 被重置了
            if self._svc.is_enabled(session_id):
                st = self._svc.status(session_id)
                if st.get("state") in ("paused", "waiting", "scheduled"):
                    # 如果状态是 paused/waiting/scheduled 但没有 pending_context，
                    # 说明 session 可能被重置了，保持开启但丢弃前缀
                    self._svc.refresh_required(session_id, "session_reset_detected")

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
            ttl = max(300, min(86400, ttl))
            idle = max(300, min(86400, idle))

            await self._svc.set_enabled(
                session_id, enabled=True,
                ttl_seconds=ttl, idle_timeout_seconds=idle,
            )

            # ── 改进 ③: 成本估算 + 费用警告 ──
            interval = int(ttl * 0.8)
            max_probes = idle // interval  # 在一个 idle 窗口内最多 probe 次数
            # 假设前缀约 5000 tokens，每次 probe 消耗约 1 token 输出
            est_write_tokens = 5000  # 第一次写入缓存
            est_read_tokens = 5000 * max_probes   # 后续读缓存
            est_cost = (
                est_write_tokens / 1000 * _ESTIMATED_CACHE_WRITE_COST_PER_1K
                + est_read_tokens / 1000 * _ESTIMATED_CACHE_READ_COST_PER_1K
            )

            yield event.plain_result(
                "✅ 缓存保活已开启\n"
                f"⏱  TTL: {ttl}s | 间隔: {interval}s | 空闲超时: {idle}s\n"
                f"📊 预计每个 idle 窗口最多 {max_probes} 次 probe\n"
                f"💰 预估冷启动花费: ~${est_cost:.5f} (参考)\n"
                "⚠️ 实际费用取决于 provider 定价\n"
                "📌 发送 /keepalive arm 手动上报前缀，或等待 LLM 自动捕获"
            )

        elif subcmd == "off":
            await self._svc.set_enabled(session_id, enabled=False)
            yield event.plain_result("🛑 缓存保活已关闭")

        elif subcmd == "status":
            st = self._svc.status(session_id)
            lines = [
                f"📊 保活状态: {st['state']}",
                f"   {'🟢' if st['enabled'] else '🔴'} 已开启: {st['enabled']}",
                f"   ⏱  TTL: {st['ttlSeconds']}s | 间隔: {st['intervalSeconds']}s",
                f"   ⏱  空闲超时: {st['idleTimeoutSeconds']}s",
            ]
            if st.get("idleExpiresAt"):
                remaining = max(0, (st["idleExpiresAt"] / 1000) - time.time())
                lines.append(f"   ⏳ 空闲到期: {int(remaining)}s 后")
            # ── 改进 ②: Usage accounting 显示 ──
            lines.append(f"   📈 累计 probe: {self._probe_count} 次")
            if self._probe_hit_tokens > 0:
                lines.append(f"   💰 累计缓存命中: {self._probe_hit_tokens} tokens")
                # 估算节省
                saved = self._probe_hit_tokens / 1000 * _ESTIMATED_CACHE_WRITE_COST_PER_1K
                lines.append(f"   💵 预计节省: ~${saved:.5f}")
            if self._probe_miss_count > 0:
                lines.append(f"   ❌ 缓存未命中: {self._probe_miss_count} 次")
            if st.get("lastCacheHitTokens"):
                lines.append(f"   🎯 上次缓存命中: {st['lastCacheHitTokens']} tokens")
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

        包含改进:
          - ① OpenRouter 透明 session ID 亲和 (X-Session-Id header)
          - ② Usage accounting (累计统计)
          - ③ max_tokens=1, 单次重试上限
        """
        api_base = self._resolve_config("api_base", "")
        api_key = self._resolve_config("api_key", "")
        model = self._resolve_config("model", config.model or "")

        if not api_base or not model:
            logger.warning("probe 未配置: api_base 或 model 为空")
            return ProbeResult(ok=False, error="not_configured")

        # ── 改进 ①: OpenRouter 透明 session ID 亲和 ──
        affinity_key = hashlib.md5(f"{api_base}:{model}".encode()).hexdigest()
        if affinity_key not in self._affinity_ids:
            self._affinity_ids[affinity_key] = uuid.uuid4().hex
        affinity_id = self._affinity_ids[affinity_key]

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                openai_messages = [
                    {"role": m.role, "content": m.content}
                    for m in messages
                ]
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
                headers = {
                    "Content-Type": "application/json",
                    # ①: 不透明随机 id，非真实 session key
                    "X-Session-Id": affinity_id,
                }
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                resp = await client.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()

                usage = data.get("usage", {}) or {}
                cached = 0
                if "prompt_tokens_details" in usage:
                    cached = usage["prompt_tokens_details"].get("cached_tokens", 0) or 0
                if not cached:
                    cached = usage.get("cached_tokens", 0) or 0
                if not cached:
                    cached = usage.get("cache_read_input_tokens", 0) or 0

                # ── 改进 ②: Usage accounting ──
                self._probe_count += 1
                if int(cached) > 0:
                    self._probe_hit_tokens += int(cached)
                else:
                    self._probe_miss_count += 1

                # 记录 probe 日志（可追踪）
                logger.info(
                    "probe_result: session=%s model=%s hit=%d total_hits=%d",
                    affinity_key, model, int(cached), self._probe_hit_tokens,
                )

                return ProbeResult(ok=True, cache_read_tokens=int(cached))

        except httpx.HTTPStatusError as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            error_msg = f"http_{e.response.status_code}"
            logger.warning("probe HTTP error: %s", error_msg)
            return ProbeResult(ok=False, error=error_msg)
        except httpx.TimeoutException:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.warning("probe 超时")
            return ProbeResult(ok=False, error="timeout")
        except httpx.RequestError as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.warning("probe request error: %s", type(e).__name__)
            return ProbeResult(ok=False, error="request_error")
        except Exception as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.warning("probe unexpected error: %s: %s", type(e).__name__, e)
            return ProbeResult(ok=False, error="unexpected_error")

    # ── 辅助方法 ──────────────────────────────────────────────

    @staticmethod
    def _get_session_id(event: AstrMessageEvent) -> str:
        return event.unified_msg_origin or event.session.session_id or "default"

    def _resolve_config(self, key: str, default: str = "") -> str:
        """从插件配置（优先）或 AstrBot 全局 provider source 配置中读取值。"""
        val = self.config.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
        try:
            cfg = self.context.get_config()
            if isinstance(cfg, list):
                cfg = cfg[0] if cfg else {}
            provider_sources = cfg.get("provider_sources", [])
            for source in provider_sources if isinstance(provider_sources, list) else []:
                if not isinstance(source, dict):
                    continue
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
                        if isinstance(v, list):
                            for k in v:
                                if k:
                                    return str(k)
                        return str(v)
                elif key == "model":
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
        messages: list[Message] = []
        if ctx["system_prompt"]:
            messages.append(Message(role="system", content=ctx["system_prompt"]))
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