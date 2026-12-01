# InfHeartOS session headers (community patch)

This is **not** an official InfHeartOS repository. It is a small, self-contained
patch against the add-on source distributed in the official build
(`InfHeartOS 1.0.14`, Blender 5.x), published under the same GPL-3.0 license so
the maintainers and other users can review and test it.

Official product and downloads:
https://infheart.tripo3d.ai/ (global) / https://infheart.tripo3d.com/ (China)

## What it solves

OpenCode Go rejects requests without the `x-opencode-session` header and
expects one stable value per conversation. InfHeartOS had no way to send a
custom header, so an OpenCode provider could not be used at all.

## What changed (573 lines, 5 files)

| File | Change |
| --- | --- |
| `src/studio/agent/llm/headers.py` | New: header normalisation, session-id shaping, placeholder resolution, merge rules |
| `src/studio/agent/llm/openai_client.py` | `_post_stream`, `stream_chat`, `stream_responses` accept `extra_headers` |
| `src/studio/agent/config.py` | `ModelOption.extra_headers`; provider defaults, model overrides |
| `src/studio/agent/runtime/agent_loop.py` | Chat and context-summary requests resolve headers from the session |
| `src/studio/model_services/requests.py` | Auxiliary requests resolve headers on a stable per-purpose id |

## Configuration

`~/.blender_ai_studio/agent/agent_config.json`:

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

`{session_id}` becomes a `ses_`-shaped id (26 base62 chars) that is stable for
one chat session; `{raw_session_id}` passes the add-on id unchanged. When the
base URL is an OpenCode host and no header is declared, the header is added
automatically, so an existing provider starts working without editing JSON.

`Content-Type` and `Accept` stay under the transport control; no configuration
means byte-for-byte the previous request.

## Verification

```
python tests/test_session_headers.py                                        # 10 unit tests
python tests/test_http_header_e2e.py                                        # real request, loopback SSE server
blender -b --factory-startup --python tests/blender_config_check.py         # config expansion inside Blender
```

Measured 2026-12-01, Blender 5.1.2 / Python 3.13.9 / Windows x64:

```
E2E headers: {"accept": "text/event-stream", "authorization": "Bearer test-key",
              "x-opencode-session": "ses_Mej5uApNk4L9TZBIV3Rb1bG9Rz", "x-team": "studio"}
E2E_OK 2 chunks
BLENDER_CHECK_OK ses_hm0vsVseYzFSnxv3W7owZiM4Ty
```

## Repository layout

* `README.upstream.md` - the README shipped with the official build.
* `SESSION-HEADERS.md` - design note and limits of this patch.
* `main` - vendor source (commit `baseline: InfHeartOS 1.0.14 vendor source`)
  plus one feature commit, so `git diff` shows exactly the patch.

## License

GPL-3.0, as the upstream add-on. Third-party notices are kept in
`THIRD_PARTY_NOTICES.md`; fonts and icons keep their own licenses.
