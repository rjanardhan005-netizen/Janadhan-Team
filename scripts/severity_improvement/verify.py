"""Integration parity, routing and fail-closed checks using real replay features."""
import json
import torch
from train import load, build, routed, WINNER, OUT, CHECKPOINT
from phytosim_v4.severity_sidecar import SeveritySidecar


def verify():
    packet = torch.load(WINNER,weights_only=True)
    x = load("test")
    helper = SeveritySidecar(CHECKPOINT,x["classes"])
    try:
        SeveritySidecar(CHECKPOINT,x["classes"][::-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted reversed class map")
    expected = routed(x,build(packet["state_dict"]),packet["scope_indices"],packet["confidence"])
    replay = x["severity_probs"].float().clone()
    changed = []
    actual = x["disease_logits"].clone()
    for i in range(len(replay)):
        p = helper.predict(x["latent"][i:i+1], actual[i:i+1])
        if p is not None:
            replay[i] = p[0]
            changed.append(i)
    assert torch.equal(actual,x["disease_logits"])
    assert torch.equal(replay.argmax(1),expected.argmax(1))
    assert torch.allclose(replay,expected,rtol=1e-5,atol=1e-5)
    graded = x["target"]>0
    y = x["target"][graded]
    before = x["severity_probs"][graded].argmax(1)==y
    after = replay[graded].argmax(1)==y
    result = {"tested":len(replay),"routed":len(changed),"graded_routed":int(graded[changed].sum()),
              "graded_wrong_to_right":int((~before & after).sum()),"graded_right_to_wrong":int((before & ~after).sum()),
              "max_abs_difference":float((replay-expected).abs().max()),"identical_stages":True,
              "identical_disease_logits":True,"reversed_map_refused":True}
    print(result)
    (OUT/"training_parity.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    with torch.inference_mode():
        verify()
