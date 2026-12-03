import pytest
from backend.contracts import schemas
from pydantic import ValidationError
@pytest.mark.parametrize('name,payload',[('CVDDM',{'image_id':'asset'}),('MCCE',{'image_id':'asset','measurements':{'pH':None,'temperature_C':27},'observed_mask':{'pH':False,'temperature_C':True}}),('AKM',{'messages':[{'role':'user','content':'Search'}]}),('DPSM',{'initial_state':{'severity':0.1},'events':[],'duration':30})])
def test_four_wire_contracts(name,payload):
    assert schemas[name][0].model_validate(payload)
def test_inconsistent_missing_mask_rejected():
    with pytest.raises(ValidationError):schemas['MCCE'][0].model_validate({'image_id':'asset','measurements':{'pH':None},'observed_mask':{'pH':True}})
