from backend.app.schemas.report import ReportGenerationRequest
from backend.app.services.report_generation import ResearchReportGenerator


def test_generate_report_with_topic_only():
    request = ReportGenerationRequest(
        topic="Artificial Intelligence in Healthcare"
    )

    report = ResearchReportGenerator().generate(request)

    assert report.topic == "Artificial Intelligence in Healthcare"
    assert report.title.startswith("Research Report:")
    assert report.executive_summary
    assert report.statistics.total_papers == 0
    assert report.statistics.total_evidence == 0
    assert report.statistics.total_claims == 0
    assert report.sections == []
    assert report.citations == []


def test_generate_report_without_knowledge_gap_analysis():
    request = ReportGenerationRequest(topic="AI Research")

    report = ResearchReportGenerator().generate(request)

    assert "Knowledge-gap analysis was not supplied." in (
        report.executive_summary
    )


def test_report_has_generated_timestamp():
    request = ReportGenerationRequest(topic="AI Research")

    report = ResearchReportGenerator().generate(request)

    assert report.generated_at is not None