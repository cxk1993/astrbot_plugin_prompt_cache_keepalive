# astrbot_plugin_prompt_cache_keepalive

LLM prompt cache 保活插件。在 AstrBot 空闲时自动发送轻量 probe 请求，保持 LLM provider 端 prompt cache 温暖，避免用户回来时因缓存过期而触发昂贵的冷启动重建。

## 原理

大多数 LLM provider 的 prompt cache 有约 **5 分钟（300s）的 TTL**。如果空闲时每隔 TTL×0.8 秒发一个轻量级 probe，下一个真实 turn 能**读缓存**而不是**重建缓存**。

本插件封装自 [prompt-cache-keepalive](https://github.com/cxk1993/prompt-cache-keepalive) 独立库（从 OpenSquilla PR #1036 提取，保留原始设计归属）。

## 安装

```bash
# 进入 AstrBot 插件目录
cd AstrBot/data/plugins

# 克隆本插件
git clone https://github.com/cxk1993/astrbot_plugin_prompt_cache_keepalive

# 安装依赖
cd astrbot_plugin_prompt_cache_keepalive
pip install -r requirements.txt

# 重启 AstrBot
```

或在 AstrBot WebUI 插件市场中搜索安装。

## 命令

| 命令 | 说明 |
|------|------|
| `/keepalive on` | 开启当前会话的缓存保活 |
| `/keepalive off` | 关闭 |
| `/keepalive status` | 查看当前状态 |
| `/keepalive arm` | 手动上报当前会话前缀，触发保活调度 |

## 工作流程

1. 用户发送 `/keepalive on` 开启保活
2. 用户正常与 LLM 对话
3. 插件在 `on_llm_response` 钩子中自动捕获请求上下文，注册为保活候选
4. 用户空闲后，保活服务按 TTL×0.8 间隔发送 probe
5. 用户回来发新消息 → 插件自动调用 `renew()` 重置空闲计时
6. 如果超过空闲超时（默认 1 小时）无交互，保活自动暂停

## 配置

在 AstrBot WebUI 插件设置中配置：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `api_base` | LLM API 地址 | 从 AstrBot 配置读取 |
| `api_key` | API Key | 从 AstrBot 配置读取 |
| `model` | 模型名 | 从 AstrBot 配置读取 |
| `ttl_seconds` | 缓存 TTL | 300（5 分钟） |
| `idle_timeout` | 空闲超时 | 3600（1 小时） |

## 作者

**cxk1993**

## 许可

MIT