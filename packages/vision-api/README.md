# vision-api

FastAPI application exposing the Vision platform over a versioned HTTP API
(`/api/v1/...`): analysis-job submission with idempotency keys, job status
reads, and event search with cursor pagination.

- Typed request/response models (Pydantic) with automatic OpenAPI docs
- Bearer-token authentication on every route; rejected requests are audited
- Depends only on `vision-contracts` and `vision-core` interfaces — storage
  and execution are injected by the composition root

See `docs/vision-platform-technical-blueprint.md` §8 for the API design.
