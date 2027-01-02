from backend.app.schemas.report import ReportGenerationRequest
from backend.app.services.report_generation import ResearchReportGenerator
from backend.app.services.report_export import ResearchReportExporter


def make_report():
    request = ReportGenerationRequest(
        topic="Artificial Intelligence in Healthcare"
    )
    return ResearchReportGenerator().generate(request)


def test_markdown_export():
    report = make_report()

    markdown = ResearchReportExporter().to_markdown(report)

    assert "# Research Report:" in markdown
    assert "Executive Summary" in markdown
    assert "Research Statistics" in markdown
    assert "References" in markdown
    assert "ResearchX AI" in markdown


def test_pdf_export():
    report = make_report()

    pdf = ResearchReportExporter().to_pdf(report)

    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 500