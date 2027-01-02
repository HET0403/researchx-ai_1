from fastapi import APIRouter
from fastapi.responses import Response

from backend.app.schemas.report import (
    ReportFormat,
    ReportGenerationRequest,
    ResearchReport,
)
from backend.app.services.report_generation import ResearchReportGenerator
from backend.app.services.report_export import ResearchReportExporter


router = APIRouter(
    prefix="/api/v1/reports",
    tags=["Research Reports"],
)

generator = ResearchReportGenerator()
exporter = ResearchReportExporter()


@router.post("/generate", response_model=ResearchReport)
async def generate_report(
    request: ReportGenerationRequest,
) -> ResearchReport:
    return generator.generate(request)


@router.post("/export/{format}")
async def export_report(
    format: ReportFormat,
    request: ReportGenerationRequest,
) -> Response:
    report = generator.generate(request)

    if format == ReportFormat.MARKDOWN:
        content = exporter.to_markdown(report)
        media_type = "text/markdown"
        filename = "researchx-report.md"
    else:
        content = exporter.to_pdf(report)
        media_type = "application/pdf"
        filename = "researchx-report.pdf"

    return Response(
        content=content if isinstance(content, bytes) else content.encode("utf-8"),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )
