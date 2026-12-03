# Future adapter integration

Implement infer(request) returning backend.gateway.Result. Register that instance under its component in a deployment-specific gateway initialization. Import runtime packages only when the operator explicitly enables that deployment. Providers may be local Python, PyTorch, ONNX, GGUF-compatible HTTP, LM Studio, Ollama or an OpenAI-compatible service. Shipped configuration is disabled.

An executable test-only example is test_adapter_contract_example in tests/test_fieldwork.py. The following complete fixture uses the production wire types without weights or a remote provider.

```python
from backend.gateway import Request, Result

class TestOnlyLanguage:
    def infer(self, request: Request) -> Result:
        assert request.component == "AKM"
        return Result(component="AKM", model_id="fixture", model_version="test",
                      available=True, status="complete", duration_ms=0,
                      outputs={"text":"fixture", "citations":[]}, error_code=None,
                      provenance="Unit test fixture")

assert TestOnlyLanguage().infer(Request(component="AKM", inputs={"messages":[]})).available
```

Future providers must resolve private asset IDs under the authenticated account, validate both directions against /api/schemas, specify input normalization and native units, propagate errors, and record checkpoint provenance. Server adapters may implement the /health handshake. The shipped assistant's SSE contract emits retrieval and done events. A future text provider should extend the contract with token and cancellation events.
