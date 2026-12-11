# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Report them privately through
GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. We aim to
reply within 5 working days.

## Supported versions

Unstall is in alpha. Only the latest release gets security fixes.

## Deployment notes

Unstall is a reverse proxy in front of your inference engine, so treat it like one:

- **Set `api_keys`** (or `UNSTALL_API_KEYS`) whenever the gateway is reachable by anyone but
  you. Without keys, anyone who can reach the port can use your engine and read session data
  through the `/unstall/v1/...` routes. Keys are compared in constant time.
- **`/metrics`, `/healthz` and `/readyz` are not authenticated**, as is usual for monitoring
  endpoints. Metrics include policy names and token counts, but no prompt content. Expose them
  only on an internal network.
- **`log_requests = true` stores prompts and completions** in the SQLite database. Leave it off
  unless you need it, and protect the database file.
- **`upstream_api_key`** is sent only to the engine. A client's gateway key is never forwarded to
  the engine.
- **`allow_force_policy`** lets clients choose a policy per request. Keep it off in production.
- **Use TLS** (`ssl_certfile` and `ssl_keyfile`) or terminate TLS at your ingress.
