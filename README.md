Claude APIM Proxy
=================
![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)
![Docs](https://img.shields.io/badge/docs-100%25-brightgreen.svg)
[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A specialized FastAPI proxy designed to route [Anthropic Claude Code](https://github.com/anthropics/claude-code) requests through strict Enterprise API Management (APIM) gateways (such as those fronting AWS Bedrock).

## Why is this necessary?


While Claude Code natively supports Amazon Bedrock (`CLAUDE_CODE_USE_BEDROCK=1`) and custom HTTP headers (`ANTHROPIC_CUSTOM_HEADERS`), many enterprise gateways introduce non-standard constraints that the CLI cannot natively handle.

This proxy acts as a middleware to solve four major APIM limitations:

1. **Custom API Paths:** Claude Code hardcodes `/v1/messages` at the end of `ANTHROPIC_BASE_URL`. This proxy exposes a standard `/v1/messages` endpoint and routes it to your enterprise's specific, custom routing path.
2. **Payload Injection:** Some APIM gateways require specific top-level JSON keys (e.g., `prompt_text` or environment tracking identifiers) for auditing. This proxy deep-merges these requirements into the outgoing request payload.
3. **Streaming Fallbacks (Fake SSE):** Strict security gateways often strip or block chunked streaming responses (`stream: true`), causing Claude Code to hang or crash. This proxy detects this, executes a blocking request to the gateway, and then simulates Server-Sent Events (SSE) back to Claude Code, maintaining UI responsiveness.
4. **Bedrock Strictness Sanitization:** Bedrock gateways often return `400 Bad Request` for payloads that don't match undocumented schema limits. This proxy intercepts and sanitizes the payloads by:
   - Limiting `cache_control` breakpoints to 4.
   - Enforcing that `tool_use` blocks only appear at the end of Assistant messages.
   - Enforcing that `tool_result` blocks only appear at the beginning of User messages.
   - Stripping empty `thinking` blocks.

## Usage (Local)

If you are NOT running a conflicting VPN (like Tailscale + Cisco Secure Client), you can run this locally:

1. Install dependencies:
   ```bash
   pip install fastapi uvicorn httpx python-dotenv
   ```
2. Create a `.env` file in this directory with your Enterprise API Subscription key (or relevant tokens). You can also override the exact gateway URL and fallback model:
   ```env
   SECURE_GPT=your_api_key_here
   APIM_GATEWAY_URL=https://apim.enterprise.com/awssig4claude37/aswsig4claude37
   DEFAULT_MODEL_ID=us.anthropic.claude-sonnet-4-6
   ```
3. Run the proxy:
   ```bash
   uvicorn src.claude_proxy.main:app --host 127.0.0.1 --port 8000
   ```
4. Connect Claude Code:
   ```bash
   export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
   export ANTHROPIC_API_KEY="dummy-key"
   claude
   ```

## Usage (Docker / VPN Isolation)

If you are running **Tailscale** alongside **Cisco Secure Client**, routing conflicts will occur on macOS. To fix this, run the proxy and the Cisco VPN inside an isolated Docker container. This keeps your Mac's global routing table intact for Tailscale while letting the proxy communicate securely with the enterprise.

### Setup

1. Open `docker-compose.yml` and update the environment variables:
   ```yaml
   environment:
     - VPN_SERVER=vpn.enterprise.com  # Replace with actual VPN endpoint
     - VPN_USER=your_enterprise_id       # Replace with your Enterprise username
   ```
2. Ensure your `.env` file exists with the `SECURE_GPT` key.
3. **Disconnect your Mac's native Cisco Secure Client** (you can safely leave Tailscale connected).

### Running

Run the container interactively (required for your password and Duo MFA prompts):

```bash
docker compose run --rm --service-ports enterprise-vpn-proxy
```

> **Tip:** You can skip the interactive prompts by adding `VPN_PASSWORD=your_password` and `VPN_MFA=1` (for push) to your `.env` file! If these are present, the connection will happen automatically.

Once connected, open a new terminal tab and connect Claude Code:

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="dummy-key"
claude
```

To stop the VPN and proxy, simply press `Ctrl+C` in the Docker terminal.

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
