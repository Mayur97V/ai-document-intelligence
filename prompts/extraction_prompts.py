"""
Prompt definitions for structured data extraction from clinical/business documents.
Uses few-shot examples to guide GPT-4 for consistent, schema-enforced outputs.
"""

SYSTEM_PROMPT = """You are a precise document data extraction assistant. 
Extract structured fields from the provided document text.
Return ONLY valid JSON matching the specified schema.
If a field cannot be determined from the text, return null for that field.
Do NOT hallucinate or infer values not explicitly stated in the document."""

CLINICAL_NOTE_SCHEMA = {
    "patient_id": "string or null",
    "date_of_service": "YYYY-MM-DD or null",
    "provider_name": "string or null",
    "diagnosis_codes": "list of strings or empty list",
    "procedures": "list of strings or empty list",
    "medications": "list of strings or empty list",
    "follow_up_date": "YYYY-MM-DD or null",
    "notes_summary": "string (max 200 chars) or null"
}

FEW_SHOT_EXAMPLES = [
    {
        "input": """Patient: John D., DOB 03/15/1980
Visit Date: 01/20/2025
Provider: Dr. Sarah Mitchell, MD
Assessment: Type 2 Diabetes Mellitus (E11.9), Hypertension (I10)
Plan: Continue Metformin 500mg BID, Lisinopril 10mg daily
Follow-up: 3 months (04/20/2025)
Notes: A1C improved to 7.2% from 8.1%. Blood pressure well controlled.""",
        
        "output": """{
    "patient_id": "John D.",
    "date_of_service": "2025-01-20",
    "provider_name": "Dr. Sarah Mitchell, MD",
    "diagnosis_codes": ["E11.9", "I10"],
    "procedures": [],
    "medications": ["Metformin 500mg BID", "Lisinopril 10mg daily"],
    "follow_up_date": "2025-04-20",
    "notes_summary": "A1C improved to 7.2% from 8.1%. Blood pressure well controlled."
}"""
    },
    {
        "input": """PROGRESS NOTE
Date: 02/10/2025
Patient: Maria L. (MRN: 44821)
Attending: Dr. James Park
Dx: Major Depressive Disorder, recurrent (F33.1)
Tx: CBT session #8. Patient reports improved mood, sleeping 7hrs/night.
Rx: Sertraline 100mg daily (no change)
Next appt: 02/24/2025""",
        
        "output": """{
    "patient_id": "Maria L. (MRN: 44821)",
    "date_of_service": "2025-02-10",
    "provider_name": "Dr. James Park",
    "diagnosis_codes": ["F33.1"],
    "procedures": ["CBT session"],
    "medications": ["Sertraline 100mg daily"],
    "follow_up_date": "2025-02-24",
    "notes_summary": "CBT session #8. Patient reports improved mood, sleeping 7hrs/night."
}"""
    }
]

BUSINESS_DOCUMENT_SCHEMA = {
    "document_type": "string or null",
    "date": "YYYY-MM-DD or null",
    "organization": "string or null",
    "key_figures": "dict of label:value pairs or empty dict",
    "action_items": "list of strings or empty list",
    "summary": "string (max 200 chars) or null"
}


def build_extraction_prompt(document_text: str, schema: dict = None, 
                            document_type: str = "clinical") -> list:
    """
    Build a complete prompt with system instructions, few-shot examples,
    and the target document for extraction.
    """
    if schema is None:
        schema = CLINICAL_NOTE_SCHEMA if document_type == "clinical" else BUSINESS_DOCUMENT_SCHEMA
    
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add few-shot examples
    if document_type == "clinical":
        for example in FEW_SHOT_EXAMPLES:
            messages.append({
                "role": "user", 
                "content": f"Extract structured data from this document:\n\n{example['input']}"
            })
            messages.append({
                "role": "assistant", 
                "content": example["output"]
            })
    
    # Add target document
    schema_str = "\n".join([f"  - {k}: {v}" for k, v in schema.items()])
    messages.append({
        "role": "user",
        "content": f"""Extract structured data from this document.
Return ONLY valid JSON matching this schema:
{schema_str}

Document:
{document_text}"""
    })
    
    return messages
