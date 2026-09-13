# Three Dockerfiles for one service

`app/` is the service. The three Dockerfiles ship it three ways and
`../measure.py` builds all three and records what each one weighs.

| File | Shape |
|---|---|
| `Dockerfile.single` | One stage. The build tool ships to production. |
| `Dockerfile.published` | The two-stage shape adapted from `jamwithai`, `COPY --from=base /app /app` and all. |
| `Dockerfile.hardened` | Copies only what runs, drops root, declares a real health check. |

Build any of them from this directory:

```bash
docker build -f Dockerfile.hardened -t p29:hardened .
docker run --rm -p 8000:8000 p29:hardened
curl -s localhost:8000/readyz
```
