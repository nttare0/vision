# vision-retail

Retail domain module for the Vision platform (blueprint §6.4):

- **Footfall counting** — entries/exits across a virtual gate with
  privacy-preserving temporary tracks (no identity, no persistence)
- **Queue estimation** — length and dwell time from tracks inside a
  configured queue region
- **Busy-period analytics** — deterministic time-bucket aggregation with
  threshold or mean-based busy flagging
- **Shelf/planogram change detection** — auditable per-region image diffs
  against a stored reference frame

Every capability emits standardized `Event` contracts (domain `retail`)
with `calibrated: 0` and detector provenance, same as the traffic module.
