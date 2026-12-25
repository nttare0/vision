# Release checklist — gate before the next tag

Status vocabulary:

- **CI-PROVEN** — an automated test exists and runs in GitHub Actions
  (Python 3.13, `requirements-test.txt`).
- **SANDBOX-PROVEN** — verified in this checkout's local suite
  (Python 3.11, see [Environment notes](#3-environment-notes-local-vs-ci)).
- **HARDWARE** — requires a real camera / real Home Assistant / Docker;
  it cannot run in CI or in the sandbox and blocks the tag until executed.

## 1. Audit checklist D + p.8 gate — automated coverage

| # | Gate item | Status | Evidence |
|---|---|---|---|
| D1 | Events intact across restart | **CI-PROVEN** | `tests/test_e2e_camera_to_event.py:77` and `:165` (pipeline start → restart → event survives) |
| D2 | Webhook delivery durable across restart | **CI-PROVEN** | `tests/test_webhook_outbox.py:153` (persist-first outbox, redelivery sweep: 2xx/409 delivered, 429/5xx retry, 4xx dead, 24 h purge) |
| D3 | HA-disabled timeline + outbox resume | **CI-PROVEN** | `tests/test_headless_sync.py:437` (`sync_outbox` durability, `resume_sync` restores queued rows); setup/unload wiring: `tests/test_init.py` `test_async_setup_entry_resumes_headless_sync`, `test_async_unload_entry_stops_headless_sync_worker` |
| D4 | RTSP disconnect → reconnect | **CI-PROVEN** (behavior) + **HARDWARE** (acceptance) | `tests/test_rtsp_source.py:56` and `:68`; real-camera cut/restore still required — see §2 |
| D5 | Cooldown / repeated events | **CI-PROVEN** | `tests/test_camera_rules.py` `TestCooldownContract` (0 = no-cooldown, ≥1 s semantics, 1 s event-id floor) + `docs/api.md` |
| D6 | Multi-object rule correctness | **CI-PROVEN** | `tests/test_camera_rules.py`: `test_two_tracks_cross_line_in_opposite_directions` (:430), `test_zone_entry_and_exit_are_per_track` (:465), `test_two_new_tracks_entering_same_frame_emit_separately`, `test_mixed_tracked_and_untracked_frame` (:539) |
| D7 | Credential redaction | **CI-PROVEN** | `tests/test_vision_core_providers.py:103`, `:110` |
| D8 | Model evaluation published | **CI-PROVEN** | `docs/evaluation.md` + `docs/evaluation-report.json` (V-17/V-20, `evaluate --min-map50` gate exits 3 on regression; report pins NMS mode + operating-point sweep) |

## 2. Runtime evidence (audit p.8) — HARDWARE, blocks the tag

These cannot be executed from CI or the sandbox (no camera, no Docker
inference host, no live Home Assistant). Record results with the
[report template](#5-real-camera-report-template) before tagging.

1. **RTSP acceptance** — disconnect and restore the camera feed; confirm
   re-detection without a restart; note camera model, camera FPS, and
   time-to-recover.
2. **Docker inference** — run the service image on the target host with
   the real stream; record p50/p95 latency and peak RSS against the
   synthetic baseline in `docs/evaluation.md` (mean 14.6 ms / p95
   16.9 ms / 68.3 FPS / 145.5 MiB on the pinned host).
3. **HA restart with outbox** — queue events while HA is down, restart,
   confirm timeline + outbox recovery (CI covers the logic; the
   acceptance run confirms it end-to-end).
4. **Model pin** — `sha256sum models/tiny-trained.onnx` must equal the
   `c7d30427…` pin in `docs/evaluation.md` (or the report and pins are
   refreshed together).

## 3. Environment notes (local vs CI)

Local suite (Python 3.11): **1203 passed / 59 skipped / 0 failed**.
The 59 skips are deliberate, by group:

- **50 config-flow tests** (27 skip sites, `tests/test_config_flow.py`)
  — skipif requires Home Assistant ≥ 2024.4 because `data_entry_flow`
  gained `.section` in 2024.4. Root cause: the pinned
  `requirements-test.txt` stack (`phcc==0.13.296`,
  `homeassistant==2025.11.2`) requires **Python ≥ 3.13**, while this
  sandbox has Python 3.11 (phcc ≥ 0.13.110 needs ≥ 3.12; local max is
  phcc 0.13.109). The tests **do run in CI** (py3.13) — this is an
  environment floor, not a defect. Do not attempt a local upgrade.
- **4 integration tests** (`tests/test_api.py:102,126,181,210`) — need
  a live HA instance (`.instance` / `.token` files).
- **3 FFmpeg sampling tests** (`tests/test_ffmpeg_sampling.py`) — the
  sandbox has no `ffmpeg` binary; they run wherever FFmpeg is installed.
- **2 real-model tests** (`tests/test_vision_detect.py`,
  `tests/test_vision_evaluate.py`) — need `models/tiny-trained.onnx`,
  which is gitignored by design (train it per
  `docs/models/tiny-trained.md`; CI ships no weights). Evaluation
  numbers come from the pinned report, not from CI.

## 4. Exact commands

Run in this order (vendor sync first — see `docs/camera-to-event-pipeline.md`
§0):

```bash
scripts/sync_vendor.py                      # no-op unless vendor changed
/tmp/v02/bin/python -m pytest -c pytest.ini -p no:nose -q   # 1203 passed / 59 skipped
ruff check .
mypy                                        # or the repo's configured invocation
# (exclude this checklist — it quotes the pattern itself)
grep -rE "Co-authored-by:|Generated with" $(git ls-files | grep -v -e pdf -e release-checklist.md) || true   # expect 0
```

CI equivalent: `.github/workflows/tests.yml` (Tests + Validate must be
green on the release commit).

## 5. Pre-tag checklist

- [ ] CI green (Tests + Validate) on the exact release commit
- [ ] Local suite: 1203 passed / 59 skipped / 0 failed
- [ ] `ruff check .` and `mypy` clean
- [ ] No co-author / generated-with lines in tracked files (0 matches)
- [ ] `sha256sum models/tiny-trained.onnx` matches the `c7d30427…` pin
      (or evaluation doc + report refreshed together)
- [ ] HARDWARE §2.1 RTSP cut/restore executed and recorded
- [ ] HARDWARE §2.2 Docker latency/RSS recorded vs `docs/evaluation.md`
- [ ] HARDWARE §2.3 HA-restart outbox recovery confirmed end-to-end
- [ ] Real-camera report filed (template below)
- [ ] Tag + release notes written; latest tag currently `v1.8.0`

## 6. Real-camera report template

```text
model sha:        <sha256sum models/tiny-trained.onnx>   (expect c7d30427…)
camera:           <model> @ <fps> fps     host: <cpu/ram>     HA: <version>
run length:       <N> minutes | events: <count>
latency:          p50 <..> ms / p95 <..> ms      peak RSS: <..> MiB
RTSP cut/restored: yes/no — time to re-detect: <..> s
webhook down→up:  restored <..> rows
HA restart:       timeline intact yes/no | outbox rows recovered: <..>
verdict:          ship / hold
```
