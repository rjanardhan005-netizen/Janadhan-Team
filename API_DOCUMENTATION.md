# HTTP interface

Use the local [OpenAPI schema](http://127.0.0.1:8974/openapi.json) or [interactive API](http://127.0.0.1:8974/docs). Register or sign in through the website first. Data and administrative routes apply the session's identity and role.

| Method and route | Operation |
|---|---|
| POST /api/auth/register, /login, /recover (all under /api/auth) | Create an account, establish a session or rotate a recovery key |
| GET /api/records/{collection} | Query by q, parent, limit (1–500) and offset |
| POST /api/records/{collection} | Create using title, payload and parent_id when required |
| PUT, DELETE /api/records/{collection}/{id} | Update or remove an owned record and its dependent data |
| POST /api/scan/{field} | Multipart file plus optional crop=x,y,width,height |
| GET /api/knowledge | Ranked keyword query with optional crop filter |
| POST /api/chat/{conversation} | Search sources, optionally attach a saved scan |
| POST /api/chat/{conversation}/events | SSE retrieval event followed by done |
| GET /api/weather | lat, lon and optional historical flag |
| POST /api/import/{collection} | UTF-8 CSV multipart upload. The transaction rolls back on a bad row |
| POST /api/research/import | Import experiment, source, dataset, metrics, optional labels and confusion |
| POST /api/jobs/{collection}/{format} | Queue a report. List records/reports and download through jobs/{id} |
| GET /api/export/{collection}/{format} | Download immediately in csv, json or pdf |
| GET /api/schemas and POST /api/gateway | Read input/output schemas and submit a versioned request |
| GET /api/health and /api/admin | Local health and restricted administrative inventory |

For a soil observation use an existing field ID and payload such as `{"pH":6.5,"instrument":"portable probe"}`. This is an input-format example. Invalid values return 422, unauthorized reads return 401, forbidden operations return 403, and inaccessible records return 404.
