EXTRACTION_PROMPT = """You are an expert at reading industrial gas cylinder markings.
These include embossed stamps, painted codes, and stenciled text on metal surfaces —
even when worn, rusty, curved, or partially obscured.

Extract ALL visible text from this cylinder image and return ONLY a raw JSON object
(no markdown, no backticks, no explanation):

{
  "owner_code": "",
  "cylinder_number": "",
  "full_id": "",
  "gas_type": "",
  "color": "",
  "manufacture_year": "",
  "test_date": "",
  "additional_markings": [],
  "raw_text": "",
  "confidence_notes": ""
}

Rules:
- owner_code: letter prefix like RMG, BOC, IOC, etc.
- cylinder_number: numeric serial, typically 4-6 digits
- full_id: owner_code + cylinder_number combined
- gas_type: O2, N2, CO2, Ar, H2 etc. infer from color if not visible
- color: visible cylinder body color
- manufacture_year / test_date: any year or date stamps
- additional_markings: any other codes, stamps, or text as a list
- raw_text: all text you can see, verbatim
- confidence_notes: flag anything unclear or ambiguous
- Use null for fields not visible
"""