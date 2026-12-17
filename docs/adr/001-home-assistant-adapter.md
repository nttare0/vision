# ADR-001: Home Assistant integration as a legacy-compatibility adapter

- **Status**: accepted
- **Date**: 2026-06

## Context

The original LLM Vision custom component accumulated nine services with
their own error handling, memory and media plumbing. The platform
rewritten under `packages/` had to coexist with those service names and
call signatures — Home Assistant users have automations bound to them.

## Decision

The component keeps its public surface (service names, fields, response
shapes) but delegates **core-first**: every service call goes through
`vision_core_bridge.py` into vision-core (`AnalysisWorker`, `Event`,
`MediaStorage`), and falls back to the legacy in-component path only when
the core raises. The contract tests freeze the service list
(`EXPECTED_SERVICES`, currently 12) so an accidental rename or
addition fails CI.

## Consequences

- Automations survive the rewrite unchanged.
- Two code paths exist; the fallback is exercised only on core errors,
  so it must keep its own tests.
- New capabilities (plate memory, announcements, usage sensors) are
  added once, in the core or the component — never duplicated in both.
