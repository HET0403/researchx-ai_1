from backend.app.providers.academic.arxiv import (
    ArxivProvider,
)

from backend.app.providers.academic.crossref import (
    CrossrefProvider,
)

from backend.app.providers.academic.semantic_scholar import (
    SemanticScholarProvider,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


def create_discovery_service() -> AcademicDiscoveryService:

    providers = [
        ArxivProvider(),
        CrossrefProvider(),
        SemanticScholarProvider(),
    ]

    return AcademicDiscoveryService(
        providers=providers
    )