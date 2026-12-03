"""Versioned, disabled-by-default inference boundary. No machine-learning imports."""
from typing import Literal,Protocol
from pydantic import BaseModel,Field
Component=Literal["CVDDM","MCCE","AKM","DPSM"]
Provider=Literal["disabled","local-python","onnx","pytorch","gguf","http","lm-studio","ollama","openai-compatible"]
class Config(BaseModel):
    component:Component
    provider:Provider="disabled"
    model_id:str=Field("",max_length=180)
    version:str=Field("",max_length=64)
    input_format:Literal["json"]="json"
    output_format:Literal["json","event-stream"]="json"
    device:Literal["cpu","cuda","external"]="cpu"
    path:str=Field("",max_length=500)
    endpoint:str=Field("",max_length=500)
class Request(BaseModel):
    schema_version:Literal["1.0"]="1.0"
    component:Component
    inputs:dict
class Result(BaseModel):
    schema_version:Literal["1.0"]="1.0"
    component:Component
    model_id:str|None=None
    model_version:str|None=None
    available:bool=False
    status:Literal["unavailable","failed","complete"]="unavailable"
    duration_ms:float=0
    outputs:dict|None=None
    confidence:float|None=Field(None,ge=0,le=1)
    error_code:str|None="ADAPTER_NOT_INSTALLED"
    provenance:str="No inference executed"
class Adapter(Protocol):
    def infer(self,request:Request)->Result:...
class Disabled:
    def infer(self,request:Request)->Result:return Result(component=request.component)
registry:dict[str,Adapter]={k:Disabled() for k in ("CVDDM","MCCE","AKM","DPSM")}
contracts={"CVDDM":(["image_id"],["disease","severity"]),"MCCE":(["image_id","measurements","observed_mask"],["hypotheses"]),"AKM":(["messages"],["text","citations"]),"DPSM":(["initial_state","events","duration"],["trajectory","intervals"])}
