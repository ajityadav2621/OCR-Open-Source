from pydantic import BaseModel
from typing import Optional, List

class CylinderData(BaseModel):
    owner_code:           Optional[str]       = None
    cylinder_number:      Optional[str]       = None
    full_id:              Optional[str]       = None
    gas_type:             Optional[str]       = None
    color:                Optional[str]       = None
    manufacture_year:     Optional[str]       = None
    test_date:            Optional[str]       = None
    additional_markings:  Optional[List[str]] = None
    raw_text:             Optional[str]       = None
    confidence_notes:     Optional[str]       = None
    source_image:         Optional[str]       = None
    engine_used:          Optional[str]       = None