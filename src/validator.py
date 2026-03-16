"""
Output Validator: Implements hallucination guardrails including
confidence scoring, regex-based validation, and human-in-the-loop
flagging for low-confidence extractions.
"""

import re
from datetime import datetime


class OutputValidator:
    """Validate LLM extraction outputs against schema and business rules."""
    
    # Confidence thresholds
    HIGH_CONFIDENCE = 0.85
    LOW_CONFIDENCE = 0.50
    
    # Known valid ICD-10 pattern
    ICD10_PATTERN = re.compile(r'^[A-Z]\d{2}(\.\d{1,4})?$')
    
    # Date pattern (YYYY-MM-DD)
    DATE_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}$')
    
    def validate(self, extraction_result: dict) -> dict:
        """
        Run full validation pipeline on extraction result.
        
        Args:
            extraction_result: Output from LLMExtractor.extract_fields()
            
        Returns:
            Validated result with confidence scores and flags
        """
        fields = extraction_result.get("extracted_fields", {})
        
        validations = {}
        total_score = 0
        field_count = 0
        flags = []
        
        for field_name, value in fields.items():
            field_result = self._validate_field(field_name, value)
            validations[field_name] = field_result
            
            if value is not None:
                total_score += field_result["confidence"]
                field_count += 1
            
            if field_result.get("flag"):
                flags.append(field_result["flag"])
        
        # Calculate overall confidence
        overall_confidence = total_score / max(field_count, 1)
        
        # Determine status
        if overall_confidence >= self.HIGH_CONFIDENCE:
            status = "approved"
        elif overall_confidence >= self.LOW_CONFIDENCE:
            status = "review_required"
        else:
            status = "rejected"
        
        return {
            "extracted_fields": fields,
            "validation": {
                "field_validations": validations,
                "overall_confidence": round(overall_confidence, 3),
                "status": status,
                "flags": flags,
                "fields_extracted": field_count,
                "fields_null": sum(1 for v in fields.values() if v is None)
            },
            "metadata": extraction_result.get("metadata", {})
        }
    
    def _validate_field(self, field_name: str, value) -> dict:
        """Validate individual field against type-specific rules."""
        
        if value is None:
            return {"confidence": 0, "valid": True, "reason": "null_field"}
        
        # Date fields
        if "date" in field_name.lower():
            return self._validate_date(field_name, value)
        
        # Diagnosis codes
        if field_name == "diagnosis_codes":
            return self._validate_diagnosis_codes(value)
        
        # String fields
        if isinstance(value, str):
            return self._validate_string(field_name, value)
        
        # List fields
        if isinstance(value, list):
            return self._validate_list(field_name, value)
        
        return {"confidence": 0.7, "valid": True, "reason": "default"}
    
    def _validate_date(self, field_name: str, value: str) -> dict:
        """Validate date format and reasonableness."""
        if not self.DATE_PATTERN.match(str(value)):
            return {
                "confidence": 0.2,
                "valid": False,
                "reason": "invalid_date_format",
                "flag": f"HALLUCINATION_RISK: {field_name} has invalid date format: {value}"
            }
        
        try:
            parsed = datetime.strptime(value, "%Y-%m-%d")
            # Check if date is reasonable (not too far in past or future)
            now = datetime.now()
            if parsed.year < 2000 or parsed > now.replace(year=now.year + 2):
                return {
                    "confidence": 0.4,
                    "valid": False,
                    "reason": "unreasonable_date",
                    "flag": f"REVIEW: {field_name} date may be unreasonable: {value}"
                }
            return {"confidence": 0.95, "valid": True, "reason": "valid_date"}
        except ValueError:
            return {
                "confidence": 0.2,
                "valid": False,
                "reason": "unparseable_date",
                "flag": f"HALLUCINATION_RISK: {field_name} cannot be parsed: {value}"
            }
    
    def _validate_diagnosis_codes(self, codes: list) -> dict:
        """Validate ICD-10 diagnosis code format."""
        if not codes:
            return {"confidence": 0.8, "valid": True, "reason": "empty_list"}
        
        invalid_codes = [c for c in codes if not self.ICD10_PATTERN.match(str(c))]
        
        if invalid_codes:
            return {
                "confidence": 0.3,
                "valid": False,
                "reason": "invalid_icd10_codes",
                "flag": f"HALLUCINATION_RISK: Invalid ICD-10 codes detected: {invalid_codes}"
            }
        
        return {"confidence": 0.95, "valid": True, "reason": "valid_icd10"}
    
    def _validate_string(self, field_name: str, value: str) -> dict:
        """Validate string fields for suspicious patterns."""
        # Check for suspiciously short extractions
        if len(value.strip()) < 2:
            return {
                "confidence": 0.3,
                "valid": False,
                "reason": "too_short",
                "flag": f"REVIEW: {field_name} extraction suspiciously short: '{value}'"
            }
        
        # Check for repetitive or garbled text (hallucination indicator)
        words = value.split()
        if len(words) > 3:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:
                return {
                    "confidence": 0.2,
                    "valid": False,
                    "reason": "repetitive_text",
                    "flag": f"HALLUCINATION_RISK: {field_name} contains repetitive text"
                }
        
        return {"confidence": 0.85, "valid": True, "reason": "valid_string"}
    
    def _validate_list(self, field_name: str, value: list) -> dict:
        """Validate list fields."""
        if not value:
            return {"confidence": 0.7, "valid": True, "reason": "empty_list"}
        
        # Check for duplicate entries
        if len(value) != len(set(str(v) for v in value)):
            return {
                "confidence": 0.6,
                "valid": True,
                "reason": "duplicates_detected",
                "flag": f"REVIEW: {field_name} contains duplicate entries"
            }
        
        return {"confidence": 0.85, "valid": True, "reason": "valid_list"}


def calculate_precision_recall(validated_results: list, 
                                ground_truth: list) -> dict:
    """
    Calculate precision and recall for extraction validation.
    
    Args:
        validated_results: List of validated extraction outputs
        ground_truth: List of known correct field values
        
    Returns:
        Dictionary with precision, recall, and F1 metrics
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for predicted, actual in zip(validated_results, ground_truth):
        pred_fields = set(k for k, v in predicted.items() if v is not None)
        true_fields = set(k for k, v in actual.items() if v is not None)
        
        true_positives += len(pred_fields & true_fields)
        false_positives += len(pred_fields - true_fields)
        false_negatives += len(true_fields - pred_fields)
    
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.001)
    
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    }
