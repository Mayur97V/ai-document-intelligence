"""
Streamlit Dashboard: Enables non-technical users to upload documents,
review AI-extracted fields, and export validated datasets.
"""

import streamlit as st
import pandas as pd
import json
from src.document_parser import DocumentParser
from src.llm_extractor import LLMExtractor
from src.validator import OutputValidator
from src.db_manager import DatabaseManager

# Page config
st.set_page_config(
    page_title="Document Intelligence Pipeline",
    page_icon="📄",
    layout="wide"
)

# Initialize components
parser = DocumentParser()
extractor = LLMExtractor()
validator = OutputValidator()
db = DatabaseManager()


def main():
    st.title("📄 AI-Powered Document Intelligence")
    st.markdown("Upload documents to extract structured data using GPT-4 with hallucination guardrails.")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        doc_type = st.selectbox("Document Type", ["clinical", "business"])
        st.divider()
        
        # Show accuracy stats
        stats = db.get_accuracy_stats()
        st.header("Pipeline Stats")
        st.metric("Documents Processed", stats["total_documents"])
        st.metric("Approval Rate", f"{stats['approval_rate']}%")
        st.metric("Avg Confidence", f"{stats['avg_confidence']:.1%}")
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Extract", "📊 Review Results", "📥 Export"])
    
    # Tab 1: Upload and Extract
    with tab1:
        st.header("Upload Document")
        
        upload_method = st.radio("Input Method", ["Upload File", "Paste Text"])
        
        document_text = None
        doc_name = "manual_input"
        
        if upload_method == "Upload File":
            uploaded_file = st.file_uploader(
                "Choose a file", type=["pdf", "txt", "md"]
            )
            if uploaded_file:
                doc_name = uploaded_file.name
                if uploaded_file.type == "application/pdf":
                    # Save temp file for PDF parsing
                    import tempfile, os
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    document_text = parser.parse(tmp_path)
                    os.unlink(tmp_path)
                else:
                    document_text = uploaded_file.read().decode("utf-8")
        else:
            document_text = st.text_area(
                "Paste document text:", height=200,
                placeholder="Paste clinical note, report, or business document here..."
            )
        
        if document_text and st.button("🚀 Extract Fields", type="primary"):
            with st.spinner("Extracting structured data with GPT-4..."):
                # Extract
                result = extractor.extract_fields(document_text, doc_type)
                
                # Validate
                validated = validator.validate(result)
                
                # Store
                record_id = db.insert(validated, doc_name)
                
                # Display results
                st.success(f"Extraction complete! Record ID: {record_id}")
                
                validation = validated["validation"]
                
                # Confidence indicator
                confidence = validation["overall_confidence"]
                if validation["status"] == "approved":
                    st.success(f"✅ Status: APPROVED (Confidence: {confidence:.1%})")
                elif validation["status"] == "review_required":
                    st.warning(f"⚠️ Status: REVIEW REQUIRED (Confidence: {confidence:.1%})")
                else:
                    st.error(f"❌ Status: REJECTED (Confidence: {confidence:.1%})")
                
                # Show extracted fields
                st.subheader("Extracted Fields")
                fields = validated["extracted_fields"]
                
                field_data = []
                for name, value in fields.items():
                    fv = validation["field_validations"].get(name, {})
                    field_data.append({
                        "Field": name,
                        "Value": str(value),
                        "Confidence": f"{fv.get('confidence', 0):.0%}",
                        "Valid": "✅" if fv.get("valid", False) else "❌"
                    })
                
                st.dataframe(pd.DataFrame(field_data), use_container_width=True)
                
                # Show flags
                if validation["flags"]:
                    st.subheader("⚠️ Flags")
                    for flag in validation["flags"]:
                        st.warning(flag)
    
    # Tab 2: Review historical results
    with tab2:
        st.header("Extraction History")
        records = db.get_all_extractions()
        
        if records:
            df = pd.DataFrame(records)
            df = df[["id", "document_name", "overall_confidence", 
                     "validation_status", "created_at"]]
            df.columns = ["ID", "Document", "Confidence", "Status", "Date"]
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No extractions yet. Upload a document to get started.")
    
    # Tab 3: Export
    with tab3:
        st.header("Export Data")
        
        if st.button("📥 Export All to CSV"):
            path = db.export_to_csv()
            if path:
                with open(path, "r") as f:
                    st.download_button(
                        "Download CSV", f.read(), 
                        "extractions_export.csv", "text/csv"
                    )
            else:
                st.warning("No data to export.")


if __name__ == "__main__":
    main()
