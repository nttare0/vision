# vision-industrial

Industrial domain module for the Vision platform (blueprint §6.5):

- **PPE compliance** — spatial presence checks: each person detection
  must be accompanied by the required gear detections (hard hat, vest, …)
- **Restricted-zone entries** — temporary tracks entering configured
  zones raise `zone_entry` events (WARNING)
- **Equipment-state changes** — visible changes per equipment area via
  deterministic region diffs against a reference frame
- **Inspection checklists** — recorded item results with an
  `inspection_completed` audit event

**Safety rule (blueprint §6.5):** this module is alerts and decision
support only. It never operates safety-critical machinery and never
bypasses existing safety interlocks.
