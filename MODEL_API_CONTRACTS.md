# Model API contracts, version 1.0

The machine-readable input and output schemas for all four components are served at /api/schemas. The request envelope contains schema_version, component and inputs. Every response carries component, model_id, model_version, available, status, duration_ms, optional outputs and confidence, error_code and provenance. A disabled response returns null outputs and confidence with ADAPTER_NOT_INSTALLED.

| Component | Input | Output on success |
|---|---|---|
| CVDDM | Opaque image_id belonging to a scan | Disease label and severity when supported |
| MCCE | image_id, measurements and an equally keyed boolean observed_mask | Hypotheses with applicability established by the future adapter |
| AKM | Ordered role/content messages | Text and citation identifiers |
| DPSM | Numeric initial_state, event list, duration | Trajectory and interval pairs |

The model center stores a provider choice, device, local path, model ID, version and optional loopback endpoint per account. No credentials belong in these fields. A health probe requires schema_version 1.0, the requested component and available=true. A successful health handshake is independent of an installed inference adapter.
