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
    crop:str|None=None
    disease:str|None=None
    region:str='unknown'
    season:str='unknown'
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
    initial_stage_probs:list[float]|None=None
    env:dict[str,float|None]|None=None
    @model_validator(mode="after")
    def observed_severity(self):
        if self.initial_state.get("severity_reliable") == 0:
            raise ValueError("Unreliable severity cannot initialize a forecast")
        if self.initial_stage_probs is None or not self.initial_stage_probs:
            if not 0 <= self.initial_state.get("severity", -1) <= 1:
                raise ValueError("Supply a measured severity fraction or stage probabilities")
        elif len(self.initial_stage_probs)!=5 or min(self.initial_stage_probs)<0 or abs(sum(self.initial_stage_probs)-1)>0.001:
            raise ValueError("Expected five normalized stage probabilities")
        return self
class VisionOutput(Wire):
    disease:str|None=None
    severity:float|None=None
    crop:str|None=None
    confidence:float|None=None
    top2_margin:float|None=None
    abstained:bool|None=None
    uncertainty_reason:str|None=None
    severity_reliable:bool|None=None
    severity_note:str|None=None
    severity_source:str|None=None
    severity_stage:str|None=None
    severity_grade:str|int|None=None
    severity_stage_probs:list[float]|None=None
    top3:list[dict]|None=None
class FusionOutput(Wire):
    hypotheses:list[str]
    causal_posteriors:dict[str,float]|None=None
    top_factors:list[dict]|None=None
    contributing_factors:list[dict]|None=None
    missing_features:list[str]|None=None
    uncertainty_entropy:float|None=None
    environmental_risk:float|None=None
    explanation:str|None=None
    disclaimer:str|None=None
class LanguageOutput(Wire):
    text:str
    citations:list[str]
class ProgressionOutput(Wire):
    trajectory:list[float]
    intervals:list[tuple[float,float]]
    scenarios:dict|None=None
    scenario_comparisons:dict|None=None
    persistence_baseline:dict|None=None
    limitations_disclaimer:str|None=None
schemas={'CVDDM':(ImageInput,VisionOutput),'MCCE':(MultimodalInput,FusionOutput),'AKM':(LanguageInput,LanguageOutput),'DPSM':(ProgressionInput,ProgressionOutput)}
