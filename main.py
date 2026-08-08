"""
LLM prompt cache 保活插件 — PromptCacheKeepalivePlugin

设计思路（参考 proactive_chat 的沉默计时 + 活跃度管理）:
  - 默认开启，无需指令操作
  - 自动识别近期活跃的会话进行保活，无视长期冷淡的会话
  - 每次新消息自动重置空闲计时和保活次数
  - Probe 配置实时从 AstrBot 当前 provider 自动读取，无需用户手动配置

用法:
  /keepalive status   — 查看当前会话保活状态
  /keepalive stats    — 查看全局统计

配置（AstrBot WebUI 插件设置）:
  - ttl_seconds: 缓存 TTL，默认 300（5 分钟）
  - idle_timeout: 空闲超时（秒），默认 3600（1 小时）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from typing import Any

import httpx

from astrbot.api import AstrBotConfig, star
from astrbot.api.event import filter, AstrMessageEvent

from prompt_cache_keepalive import (
    ChatConfig,
    Message,
    ProbeResult,
    PromptCacheKeepaliveCandidate,
    PromptCacheKeepaliveService,
)

logger = logging.getLogger(__name__)

_PROBE_MESSAGE_TEXT = "prompt-cache-keepalive probe; reply with a single token."
_ESTIMATED_CACHE_WRITE_COST_PER_1K = 0.003
_ESTIMATED_CACHE_READ_COST_PER_1K = 0.0003


@star.register(
    name="prompt_cache_keepalive",
    desc="LLM prompt cache 保活插件。在空闲时自动发送轻量 probe 请求，保持 provider 端缓存温暖。",
    author="cxk1993",
    version="0.3.0",
)
class KeepalivePlugin(star.Star):
    def __init__(self, context: star.Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self._svc: PromptCacheKeepaliveService | None = None

        # 会话活跃度追踪（参考 proactive_chat 的 last_message_times）
        self._last_active: dict[str, float] = {}
        # 会话最后使用的 provider 信息缓存（session_id -> dict）
        self._session_providers: dict[str, dict[str, str]] = {}

        # 清理任务
        self._cleanup_task: asyncio.Task[None] | None = None

        # Usage accounting
        self._probe_count: int = 0
        self._probe_hit_tokens: int = 0
        self._probe_miss_count: int = 0

        # OpenRouter 亲和 ID
        self._affinity_ids: dict[str, str] = {}

    # ── 生命周期 ──────────────────────────────────────────────

    async def initialize(self) -> None:
        self._svc = PromptCacheKeepaliveService(probe_fn=self._probe_fn)
        # 启动后台清理任务，每 60s 扫描一次冷淡会话
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("prompt_cache_keepalive v0.3.0 initialized")

    async def terminate(self) -> None:
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        if self._svc:
            await self._svc.close()
            self._svc = None
        logger.info("prompt_cache_keepalive terminated")

    # ── 消息监听（参考 proactive_chat 的 event_message_type 模式）──

    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=999)
    async def on_friend_message(self, event: AstrMessageEvent) -> None:
        await self._on_message(event)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=998)
    async def on_group_message(self, event: AstrMessageEvent) -> None:
        await self._on_message(event)

    async def _on_message(self, event: AstrMessageEvent) -> None:
        """每条消息触发：更新活跃度 + 自动开启保活 + 重置计时。"""
        if self._svc is None:
            return
        session_id = event.unified_msg_origin or event.session.session_id or "default"
        now = time.time()

        # ① 更新最后活跃时间
        self._last_active[session_id] = now

        # ② 记录该会话的 provider 信息（用于后续 probe）
        self._cache_provider_info(session_id)

        # ③ 如果该会话还没开启保活，自动开启
        if not self._svc.is_enabled(session_id):
            ttl = self._get_ttl()
            idle = self._get_idle_timeout()
            await self._svc.set_enabled(
                session_id, enabled=True,
                ttl_seconds=ttl, idle_timeout_seconds=idle,
            )

        # ④ 每次消息重置空闲计时
        self._svc.renew(session_id)

    # ── 后台清理任务（冷淡会话自动暂停保活）──

    async def _cleanup_loop(self) -> None:
        """每 60s 扫描一次，超过 idle_timeout 无消息的会话自动暂停保活。"""
        try:
            while True:
                await asyncio.sleep(60)
                if self._svc is None:
                    continue
                now = time.time()
                idle_timeout = self._get_idle_timeout()
                for session_id, last_active in list(self._last_active.items()):
                    if now - last_active > idle_timeout:
                        # 超过空闲超时，暂停保活（不报错，安静释放）
                        await self._svc.set_enabled(session_id, enabled=False)
                        self._last_active.pop(session_id, None)
                        self._session_providers.pop(session_id, None)
                        logger.debug(
                            "keepalive paused for idle session: %s",
                            session_id[:50],
                        )
        except asyncio.CancelledError:
            raise

    # ── 命令 ─────────────────────────────────────────────────

    @filter.command("keepalive")
    async def _cmd_keepalive(
        self, event: AstrMessageEvent, subcmd: str = "status"
    ) -> None:
        """保活状态查询。"""
        if self._svc is None:
            yield event.plain_result("⚠️ 保活插件未初始化")
            return

        session_id = event.unified_msg_origin or event.session.session_id or "default"

        if subcmd == "status":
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
            lines.append(f"   📈 累计 probe: {self._probe_count} 次")
            if self._probe_hit_tokens > 0:
                lines.append(f"   💰 累计缓存命中: {self._probe_hit_tokens} tokens")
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

        elif subcmd == "stats":
            active_count = sum(
                1 for sid in self._last_active
                if self._svc.is_enabled(sid)
            )
            lines = [
                f"📊 全局保活统计",
                f"   👥 活跃会话: {len(self._last_active)} 个",
                f"   🟢 保活中: {active_count} 个",
                f"   📈 累计 probe: {self._probe_count} 次",
                f"   💰 累计缓存命中: {self._probe_hit_tokens} tokens",
            ]
            if self._probe_miss_count > 0:
                lines.append(f"   ❌ 缓存未命中: {self._probe_miss_count} 次")
            yield event.plain_result("\n".join(lines))

        else:
            yield event.plain_result(
                "用法:\n"
                "  /keepalive status  — 查看当前会话状态\n"
                "  /keepalive stats   — 查看全局统计"
            )

    # ── ProbeFn ───────────────────────────────────────────────

    async def _probe_fn(
        self, messages: list[Message], config: ChatConfig
    ) -> ProbeResult:
        """发送保活 probe 到 LLM provider。

        每次 probe 实时从 AstrBot 配置读取 provider 信息，
        不依赖初始化时缓存的配置，避免配置变更后 probe 失效。
        """
        # 每次 probe 实时读取 AstrBot 配置
        api_base, api_key, model = self._resolve_provider_config()

        if not api_base or not model:
            # 静默失败，不报 warning（默认开启模式，安静点好）
            return ProbeResult(ok=False, error="not_configured")

        # OpenRouter 亲和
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
                    "role": "user", "content": _PROBE_MESSAGE_TEXT,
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
                    "X-Session-Id": affinity_id,
                }
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                resp = await client.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    json=payload, headers=headers,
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

                self._probe_count += 1
                if int(cached) > 0:
                    self._probe_hit_tokens += int(cached)
                else:
                    self._probe_miss_count += 1

                logger.debug(
                    "probe: model=%s hit=%d total_hits=%d",
                    model, int(cached), self._probe_hit_tokens,
                )

                return ProbeResult(ok=True, cache_read_tokens=int(cached))

        except httpx.HTTPStatusError as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.debug("probe HTTP %s: %s", e.response.status_code, model)
            return ProbeResult(ok=False, error=f"http_{e.response.status_code}")
        except httpx.TimeoutException:
            self._probe_count += 1
            self._probe_miss_count += 1
            return ProbeResult(ok=False, error="timeout")
        except httpx.RequestError as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.debug("probe request error: %s", type(e).__name__)
            return ProbeResult(ok=False, error="request_error")
        except Exception as e:
            self._probe_count += 1
            self._probe_miss_count += 1
            logger.debug("probe error: %s: %s", type(e).__name__, e)
            return ProbeResult(ok=False, error="unexpected_error")

    # ── 辅助方法 ──────────────────────────────────────────────

    def _get_ttl(self) -> int:
        try:
            return max(300, min(86400, int(self.config.get("ttl_seconds", 300))))
        except (ValueError, TypeError):
            return 300

    def _get_idle_timeout(self) -> int:
        try:
            return max(300, min(86400, int(self.config.get("idle_timeout", 3600))))
        except (ValueError, TypeError):
            return 3600

    def _cache_provider_info(self, session_id: str) -> None:
        """记录会话当前使用的 provider 配置。"""
        try:
            # 获取当前会话的 provider
            prov = self.context.get_using_provider()
            if prov is None:
                return
            pcfg = prov.provider_config or {}
            api_base = pcfg.get("api_base", "") or ""
            keys = pcfg.get("key", [])
            api_key = keys[0] if isinstance(keys, list) and keys else ""
            model = prov.get_model() or ""
            if api_base and model:
                self._session_providers[session_id] = {
                    "api_base": api_base,
                    "api_key": api_key,
                    "model": model,
                }
        except Exception:
            pass

    def _get_cached_provider_info(self) -> dict[str, str]:
        """返回第一个缓存的 provider 信息，或从 AstrBot 全局配置读取。"""
        # 优先使用缓存的（最近会话的 provider）
        for info in self._session_providers.values():
            if info.get("api_base") and info.get("model"):
                return info

        # 回退：从 cmd_config 读取
        api_base, api_key, model = self._resolve_provider_config()
        return {"api_base": api_base, "api_key": api_key, "model": model}

    def _resolve_provider_config(self) -> tuple[str, str, str]:
        """实时从 AstrBot 全局配置读取第一个可用的 provider 配置。"""
        try:
            cfg = self.context.get_config()
            if isinstance(cfg, list):
                cfg = cfg[0] if cfg else {}

            # 从 provider_sources 找第一个启用的 api_base 和 key
            sources = cfg.get("provider_sources", [])
            for source in sources if isinstance(sources, list) else []:
                if not isinstance(source, dict):
                    continue
                if source.get("enable", True) is False:
                    continue
                src_type = source.get("type", "")
                api_base = source.get("api_base", "") or ""
                if not api_base:
                    continue
                # 只取 chat completion 类型的 provider
                if src_type not in ("openai_chat_completion",):
                    continue
                keys = source.get("key", [])
                api_key = keys[0] if isinstance(keys, list) and keys else ""

                # 找对应的 provider 配置中的 model
                model = ""
                providers = cfg.get("provider", [])
                if isinstance(providers, list):
                    for p in providers:
                        if isinstance(p, dict) and p.get("provider_source_id") == source.get("id", ""):
                            m = p.get("model", "")
                            if m:
                                model = m
                                break
                if model:
                    return api_base, api_key, model

            # 如果 provider_sources 没找到，尝试从 provider 配置直接读
            providers = cfg.get("provider", [])
            if isinstance(providers, list):
                for p in providers:
                    if isinstance(p, dict) and p.get("enable", True) is not False:
                        # 通过 provider_source_id 反向查找 source
                        src_id = p.get("provider_source_id", "")
                        for s in sources if isinstance(sources, list) else []:
                            if isinstance(s, dict) and s.get("id") == src_id:
                                api_base = s.get("api_base", "") or ""
                                if api_base:
                                    keys = s.get("key", [])
                                    api_key = keys[0] if isinstance(keys, list) and keys else ""
                                    model = p.get("model", "")
                                    if model:
                                        return api_base, api_key, model
        except Exception:
            pass

        return "", "", ""

    # ── 钩子方法（为 probe 准备候选前缀）──

    @filter.on_llm_request()
    async def _on_llm_request(
        self, event: AstrMessageEvent, req: Any
    ) -> None:
        """捕获 LLM 请求上下文，用于后续构建保活候选。"""
        if self._svc is None:
            return
        session_id = event.unified_msg_origin or event.session.session_id or "default"

        # 如果有 contexts，构建候选
        contexts = list(getattr(req, "contexts", []) or [])
        system_prompt = getattr(req, "system_prompt", "") or ""
        model = getattr(req, "model", "") or ""

        if not contexts and hasattr(req, "prompt"):
            # 如果只有 prompt，没法构建完整上下文，跳过
            return

        # 构建消息列表
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        for msg in contexts:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                texts = [
                    c.get("text", "")
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "text"
                ]
                content = " ".join(texts) if texts else str(content)
            messages.append(Message(role=role, content=str(content)))

        if not messages:
            return

        candidate = PromptCacheKeepaliveCandidate(
            session_key=session_id,
            provider_id="astrbot",
            model=model or self._get_cached_provider_info().get("model", ""),
            messages=tuple(messages),
            tools=(),
            config=ChatConfig(model=model or ""),
        )
        self._svc.record_candidate(candidate)