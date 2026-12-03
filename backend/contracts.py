"""Portable wire types for future inference implementations."""
from pydantic import BaseModel,Field,model_validator,ConfigDict
from typing import Literal
class Wire(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
class ImageInput(Wire):
    image_id:str=Field(min_length=1,max_length=100)
class MultimodalInput(ImageInput):
    measurements:dict[str,float|None]
    observed_mask:dict[str,bool]
    @model_validator(mode='after')
    def observed(self):
        if self.measurements.keys()!=self.observed_mask.keys() or any(self.observed_mask[k]!=(v is not None) for k,v in self.measurements.items()):raise ValueError('Observed mask must match supplied values')
        return self
class Turn(Wire):
    role:Literal['user','assistant','system']
    content:str=Field(max_length=30000)
class LanguageInput(Wire):
    messages:list[Turn]=Field(max_length=100)
class ProgressionInput(Wire):
    initial_state:dict[str,float]
    events:list[dict]=Field(max_length=365)
    duration:int=Field(ge=1,le=365)
class VisionOutput(Wire):
    disease:str|None=None
    severity:float|None=None
class FusionOutput(Wire):
    hypotheses:list[str]
class LanguageOutput(Wire):
    text:str
    citations:list[str]
class ProgressionOutput(Wire):
    trajectory:list[float]
    intervals:list[tuple[float,float]]
schemas={'CVDDM':(ImageInput,VisionOutput),'MCCE':(MultimodalInput,FusionOutput),'AKM':(LanguageInput,LanguageOutput),'DPSM':(ProgressionInput,ProgressionOutput)}
