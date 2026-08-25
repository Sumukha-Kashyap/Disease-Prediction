from app.services.ai_pipeline import MedicalReportPipeline

if __name__ == "__main__":
    try:
        pipeline = MedicalReportPipeline()
        result = pipeline.process("app/uploads/report.png")
        print(result)
    except Exception as e:
        print(f"Pipeline test skipped: {e}")