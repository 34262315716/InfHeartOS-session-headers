# Per-model request headers (OpenCode Go session id)

## Why

OpenCode Go started rejecting requests on 2026-09-05 that do not carry
`x-opencode-session`, and it expects the same id for every request of one
conversation ("so we can optimise routing and prompt caching"). The add-on had
no way to send a custom header: the transport built a fixed set of three.

## What changed

| File | Change |
| --- | --- |
| `src/studio/agent/llm/headers.py` | New: header normalisation, session-id shaping, placeholder resolution, merge rules |
| `src/studio/agent/llm/openai_client.py` | `_post_stream`, `stream_chat`, `stream_responses` accept `extra_headers` and merge them into the request |
| `src/studio/agent/config.py` | `ModelOption.extra_headers`; provider-level entries are defaults, model-level entries override them |
| `src/studio/agent/runtime/agent_loop.py` | Chat and context-summary requests resolve headers from the session id |
| `src/studio/model_services/requests.py` | Auxiliary requests (`request_text`) resolve headers too, on a stable per-purpose id |

Configuration, in `~/.blender_ai_studio/agent/agent_config.json`:

```json
{
  "providers": {
    "opencode": {
      "base_url": "https://opencode.ai/inference/go/v1",
      "api_key": "...",
      "extra_headers": {"x-opencode-session": "{session_id}"},
      "models": [{"id": "grok-code"}]
    }
  }
}
```

Any header can be declared, provider-wide or per model. Placeholders:

* `{session_id}` - OpenCode-shaped id (`ses_` + 26 base62 chars), stable per chat session.
* `{raw_session_id}` - the add-on session id, for gateways that accept an opaque value.

When the base URL is an OpenCode host and no header was declared, the session
header is added automatically, so an existing OpenCode provider starts working
without editing JSON.

## Behaviour and limits

* Declared headers are applied after the transport defaults. `Content-Type` and
  `Accept` are kept under the transport control so a bad entry cannot break SSE.
* Auxiliary requests (asset names, tags, summaries) use `aux:<purpose>` as a
  fallback id, which keeps them stable instead of sending a new value per call.
* No configuration means no extra header, byte-for-byte the previous behaviour.
* Header values are never logged; `headers.describe()` masks `Authorization`.

## Verification

```
python tests/test_session_headers.py        # 10 unit tests
python tests/test_http_header_e2e.py        # real request through a loopback SSE server
blender -b --factory-startup --python tests/blender_config_check.py   # config expansion in Blender
```

Observed on 2026-12-01, Blender 5.1.2 / Python 3.13.9 / Windows x64:

```
E2E headers: {"accept": "text/event-stream", "authorization": "Bearer test-key",
              "x-opencode-session": "ses_Mej5uApNk4L9TZBIV3Rb1bG9Rz", "x-team": "studio"}
E2E_OK 2 chunks
BLENDER_CHECK_OK ses_hm0vsVseYzFSnxv3W7owZiM4Ty
```
