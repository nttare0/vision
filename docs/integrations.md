# Connecting Vision to other systems

Vision deliberately ships **no proprietary broker**. Every integration is
a plain, documented protocol you can point Node-RED, n8n, Home Assistant,
a Grafana webhook, a Slack bridge or your own service at. This page is
the map: pick the surface that matches how much latency and coupling you
can tolerate.

| Surface | Direction | Latency | Auth | Best for |
|---|---|---|---|---|
| **Home Assistant services & entities** | in-process | instant | HA user | Automations already inside HA |
| **REST API** (`/api/v1/*`) | pull | on demand | bearer token | Dashboards, one-shot jobs, backfill |
| **Webhook** (`VISION_WEBHOOK_URL`) | push | near-instant | HMAC-SHA256 signature | n8n, Node-RED, Zapier, custom services |
| **SSE stream** (`/api/v1/events/stream`) | push | instant | bearer token | Live UIs, long-running consumers |
| **Edge agent sync** | push | batched | bearer token | Offline/edge sites that reconnect |
| **Calendar entity** (`calendar.llmvision`) | pull | on demand | HA user | Human-facing timeline in HA |
| **`GET /metrics`** (Prometheus) | pull | every scrape | bearer token | Grafana/Prometheus/alerting |

Everything is **persist-first**: an event is written to SQLite before any
outbound delivery is attempted, so a consumer that is down never loses an
event — it is retried, dead-lettered and inspectable instead
(see [delivery status](#delivery-status--dead-letters)).

---

## Webhooks (push, recommended)

Set one URL — or several, comma-separated — and every persisted event at
or above `VISION_WEBHOOK_MIN_SEVERITY` (default `warning`) is POSTed as
JSON:

```bash
VISION_WEBHOOK_URL="https://n8n.example.com/webhook/vision,https://node-red.example.com/vision"
VISION_WEBHOOK_MIN_SEVERITY=warning
VISION_WEBHOOK_TIMEOUT=5
```

Each destination gets **its own outbox row**, retry schedule and
dead-letter status, so one slow endpoint never delays the others.

### Signed deliveries

Set a secret and every request carries an HMAC-SHA256 signature over the
exact bytes sent:

```bash
VISION_WEBHOOK_SECRET="a-long-random-string"
# optional, per destination (rotate one integration at a time):
VISION_WEBHOOK_SECRETS='{"https://n8n.example.com/webhook/vision": "n8n-key"}'
```

```
POST /webhook/vision HTTP/1.1
Content-Type: application/json
X-Vision-Event-Type: zone_entry
X-Vision-Event-Id: cam:1:w1700000000:s0
X-Vision-Timestamp: 1700000000
X-Vision-Signature: sha256=5f1c…e9

{"event_id":"cam:1:w1700000000:s0","source_id":"cam1",…}
```

The signed message is `f"{X-Vision-Timestamp}." + body`. Always verify
against the **raw request body** (before JSON parsing), and reject
timestamps outside a small window (5 minutes is typical) so a captured
request cannot be replayed. Receivers without a configured secret are
delivered unsigned — useful for a dashboard you own, never for a public
endpoint.

**Python (FastAPI/Flask)**

```python
import hashlib, hmac, time

def verify(secret: str, body: bytes, timestamp: str, signature: str,
           tolerance: int = 300) -> bool:
    if not signature.startswith("sha256="):
        return False
    if abs(time.time() - int(timestamp)) > tolerance:
        return False
    expected = hmac.new(
        secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(signature[len("sha256="):], expected)

@app.post("/vision")
async def receive(request: Request):
    body = await request.body()
    if not verify(SECRET, body, request.headers["x-vision-timestamp"],
                  request.headers["x-vision-signature"]):
        raise HTTPException(status_code=401, detail="bad signature")
    event = json.loads(body)   # only after verification
    ...
```

**Node.js (Express)**

```js
const crypto = require("crypto");

app.post("/vision", express.raw({ type: "application/json" }), (req, res) => {
  const ts = req.header("x-vision-timestamp");
  const got = (req.header("x-vision-signature") || "").replace("sha256=", "");
  const expected = crypto
    .createHmac("sha256", process.env.VISION_WEBHOOK_SECRET)
    .update(`${ts}.`)
    .update(req.body)          // raw Buffer — do not JSON.parse first
    .digest("hex");
  const fresh = Math.abs(Date.now() / 1000 - Number(ts)) < 300;
  if (!fresh || got.length !== expected.length ||
      !crypto.timingSafeEqual(Buffer.from(got), Buffer.from(expected))) {
    return res.sendStatus(401);
  }
  const event = JSON.parse(req.body.toString());
  res.sendStatus(202);
});
```

**Retry semantics** — `2xx` (and `409`, meaning "already have it") is
delivered; network errors, `429` and `5xx` retry with exponential backoff
(2 s → 300 s cap, 8 attempts); any other `4xx` is a permanent rejection
and goes straight to the dead-letter queue. Return a `4xx` only when the
payload itself is unacceptable, otherwise a poison message will retry
eight times.

### Delivery status & dead letters

```bash
curl -H "Authorization: Bearer $TOKEN" http://localhost:8080/api/v1/webhook-outbox
```

```json
{"pending": 0, "delivered": 41, "dead": 1,
 "dead_letters": [{"event_id": "cam:1:…", "attempts": 8,
                   "last_status": "503", "destination": "https://n8n.example.com/…"}]}
```

Destinations are credential-redacted. Delivered rows are kept 24 h, then
purged. Nothing here needs a dashboard: poll it, or scrape it into
Grafana. For a probe-safe liveness check use `GET /api/v1/health`, which
also reports live-stream counters (`subscribers`, `published`,
`dropped`) next to job queue depth.

---

## Live event stream (SSE)

For consumers that want the event the moment it is persisted, without
webhook signing or a broker:

```bash
curl -N -H "Authorization: Bearer $TOKEN" \
  "http://localhost:8080/api/v1/events/stream?source_id=cam1&min_severity=warning"
```

```
retry: 3000
event: ready
data: {"status":"ready","subscribers":1}

event: event
id: cam:1:w1700000000:s0
data: {"event_id":"cam:1:w1700000000:s0",…}

: heartbeat
```

- **Filters** narrow the stream server-side: `source_id`, `event_type`,
  `min_severity`.
- **Live-only**: there is no replay. Use the `id:` of the last frame you
  processed and backfill with `GET /api/v1/events` (cursor pagination)
  after a reconnect — that is why every frame carries an `id`.
- **Slow consumers are dropped-oldest**, never backpressured: a busy
  stream can miss frames but can never stall a camera or the ingest path.
- `VISION_EVENT_STREAM=0` disables the route entirely.
- The hub is **process-local**: with several API replicas each replica
  streams the events it emitted itself. For multi-replica fan-out use the
  webhook surface (one row per destination) behind a load balancer, or a
  message broker of your own in front of the webhook.

Browser usage:

```js
const source = new EventSource("/api/v1/events/stream");
source.addEventListener("event", (msg) => {
  const event = JSON.parse(msg.data);
  console.log(msg.lastEventId, event.event_type, event.source_id);
});
```

`EventSource` cannot send an `Authorization` header — put the stream
behind your reverse proxy's auth, or use `fetch` with a `ReadableStream`
reader when you need bearer tokens in the browser.

---

## Home Assistant

Already inside HA? Use the integration directly — no network hop, no
token:

- **Services** — `llmvision.image_analyzer`, `video_analyzer`,
  `stream_analyzer`, `data_analyzer`, `create_event`, `query_events`,
  plus TTS and plate services (see the service reference in
  [`README.md`](../README.md)).
- **Calendar** — `calendar.llmvision` exposes the timeline, so
  `calendar` triggers and Lovelace cards see analysed events without any
  REST plumbing.
- **Headless sync** — with `headless_url` + `headless_token` configured,
  HA forwards timeline events to a headless Vision instance, queued
  durably and resumed after a restart.
- **Bus event `llmvision_event`** — every timeline write (created,
  edited, deleted) is mirrored onto the HA event bus, so automations
  react to the write itself instead of polling the calendar. Only
  durable writes are announced: an insert that failed is never
  published.

  ```yaml
  triggers:
    - trigger: event
      event_type: llmvision_event
      event_data:
        action: created        # created | updated | deleted
        camera_name: Front Door
  actions:
    - action: notify.mobile_app
      data:
        message: "{{ trigger.event.data.title }}"
  ```

  Payload fields: `action`, `uid`, `title`, `description`, `start`,
  `end` (ISO-8601), `camera_name`, `category`, `label`, and `key_frame`
  (basename only — never a filesystem path).

### Bridging HA to MQTT / other buses

Vision does not couple itself to an MQTT broker: the HA automation engine
already has one. Relay events with an automation, keeping the secret out
of the templates:

```yaml
automation:
  - alias: "Vision → MQTT"
    triggers:
      - trigger: event
        event_type: llmvision_event
        event_data:
          action: created
    actions:
      - action: mqtt.publish
        data:
          topic: >-
            vision/{{ trigger.event.data.camera_name
                      | slugify | default('unknown') }}/events
          qos: 1
          retain: false
          payload: "{{ trigger.event.data | tojson }}"
```

The same pattern works for `notify.*`, `rest_command`, Telegram, Matrix —
anything HA can call. This keeps the deterministic path intact (blueprint
rule: the LLM never sits between a detection and an action).

---

## REST API recipes

**Submit an analysis job and wait for it** (n8n, Node-RED, curl):

```bash
curl -s -X POST http://localhost:8080/api/v1/analysis-jobs \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"source_id":"cam1","task":"describe_media","prompt":"What changed?"}'
# → 202 {"job_id":"…"}; poll GET /api/v1/analysis-jobs/{job_id} until
#   status is succeeded/failed; on success event_id names the result.
```

**Backfill events into a warehouse** — `GET /api/v1/events` with
`started_after` / `started_before` and `next_cursor` until it is null:

```bash
cursor=""
while :; do
  page=$(curl -s -H "Authorization: Bearer $TOKEN" \
    "http://localhost:8080/api/v1/events?limit=200&started_after=2026-01-01T00:00:00Z${cursor:+&cursor=$cursor}")
  echo "$page" | jq -c '.events[]' >> events.ndjson
  cursor=$(echo "$page" | jq -r '.next_cursor // empty')
  [ -z "$cursor" ] && break
done
```

**Acknowledge from a downstream system** — `POST
/api/v1/events/{event_id}/ack` marks the event handled (idempotent,
audited), so Vision's own pending/handled view stays truthful even when
the human acted in Slack.

**Edge/offline sites** — the edge agent buffers events locally and syncs
with `POST /api/v1/events` (idempotent on `event_id`), so retries never
duplicate rows.

---

## Choosing a surface

- **Automating inside HA** → services + calendar trigger. Nothing else.
- **External workflow engine (n8n/Node-RED/Zapier)** → signed webhook.
  It survives restarts, retries, and tells you what is stuck.
- **A live dashboard** → SSE; backfill with REST on reconnect.
- **Analytics / warehouse** → REST pagination loop, hourly.
- **Monitoring/alerting** → scrape `GET /metrics` (queue depth, webhook
  backlog and dead letters, stream drops, camera states); see the
  operations guide's Prometheus section.
- **Two-way state** → acknowledge over REST once your system handled the
  event; do not re-post it.

### Topology limits worth knowing

- The SSE hub and the camera sessions live in **one process** (the API
  process is the single owner — V-11). Scale by running one API replica
  per camera fleet, or accept that replicas stream only their own events.
- The webhook outbox is SQLite in the shared data directory: several
  processes may enqueue, one delivery loop drains (per process). Do not
  point two API replicas at the same data directory over NFS.
- There is no built-in MQTT/Kafka producer. Deliberate: the webhook +
  HA automation path covers those without adding a broker dependency to
  the deterministic event path.
