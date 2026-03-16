"""
Database Manager: Handles SQLite operations for storing and querying
validated extraction results.
"""

import sqlite3
import json
from datetime import datetime


class DatabaseManager:
    """Manage SQLite database for extraction results."""
    
    def __init__(self, db_path: str = "extractions.db"):
        self.db_path = db_path
        self._initialize_db()
    
    def _initialize_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS extractions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_name TEXT,
                    document_type TEXT,
                    extracted_fields TEXT,
                    overall_confidence REAL,
                    validation_status TEXT,
                    flags TEXT,
                    model_used TEXT,
                    tokens_used INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS extraction_fields (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    extraction_id INTEGER,
                    field_name TEXT,
                    field_value TEXT,
                    confidence REAL,
                    is_valid BOOLEAN,
                    FOREIGN KEY (extraction_id) REFERENCES extractions(id)
                )
            """)
            conn.commit()
    
    def insert(self, validated_result: dict, document_name: str = "unknown") -> int:
        """
        Insert a validated extraction result into the database.
        
        Args:
            validated_result: Output from OutputValidator.validate()
            document_name: Name/identifier of source document
            
        Returns:
            ID of inserted extraction record
        """
        validation = validated_result.get("validation", {})
        metadata = validated_result.get("metadata", {})
        fields = validated_result.get("extracted_fields", {})
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                INSERT INTO extractions 
                (document_name, document_type, extracted_fields, 
                 overall_confidence, validation_status, flags,
                 model_used, tokens_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                document_name,
                metadata.get("document_type", "unknown"),
                json.dumps(fields),
                validation.get("overall_confidence", 0),
                validation.get("status", "unknown"),
                json.dumps(validation.get("flags", [])),
                metadata.get("model", "unknown"),
                metadata.get("tokens_used", 0)
            ))
            
            extraction_id = cursor.lastrowid
            
            # Insert individual field records
            field_validations = validation.get("field_validations", {})
            for field_name, value in fields.items():
                field_val = field_validations.get(field_name, {})
                conn.execute("""
                    INSERT INTO extraction_fields
                    (extraction_id, field_name, field_value, confidence, is_valid)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    extraction_id,
                    field_name,
                    json.dumps(value) if not isinstance(value, str) else value,
                    field_val.get("confidence", 0),
                    field_val.get("valid", False)
                ))
            
            conn.commit()
            return extraction_id
    
    def get_all_extractions(self) -> list:
        """Retrieve all extraction records."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM extractions ORDER BY created_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]
    
    def get_extraction_by_id(self, extraction_id: int) -> dict:
        """Retrieve a specific extraction with its field details."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            extraction = conn.execute(
                "SELECT * FROM extractions WHERE id = ?", (extraction_id,)
            ).fetchone()
            
            if not extraction:
                return None
            
            fields = conn.execute(
                "SELECT * FROM extraction_fields WHERE extraction_id = ?",
                (extraction_id,)
            ).fetchall()
            
            return {
                "extraction": dict(extraction),
                "fields": [dict(f) for f in fields]
            }
    
    def get_accuracy_stats(self) -> dict:
        """Calculate overall extraction accuracy statistics."""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM extractions"
            ).fetchone()[0]
            
            approved = conn.execute(
                "SELECT COUNT(*) FROM extractions WHERE validation_status = 'approved'"
            ).fetchone()[0]
            
            review = conn.execute(
                "SELECT COUNT(*) FROM extractions WHERE validation_status = 'review_required'"
            ).fetchone()[0]
            
            rejected = conn.execute(
                "SELECT COUNT(*) FROM extractions WHERE validation_status = 'rejected'"
            ).fetchone()[0]
            
            avg_confidence = conn.execute(
                "SELECT AVG(overall_confidence) FROM extractions"
            ).fetchone()[0] or 0
            
            return {
                "total_documents": total,
                "approved": approved,
                "review_required": review,
                "rejected": rejected,
                "approval_rate": round(approved / max(total, 1) * 100, 1),
                "avg_confidence": round(avg_confidence, 3)
            }
    
    def export_to_csv(self, output_path: str = "extractions_export.csv"):
        """Export all extractions to CSV for downstream analytics."""
        import pandas as pd
        
        records = self.get_all_extractions()
        if not records:
            return None
        
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        return output_path
