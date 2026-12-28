from itertools import combinations

from backend.app.schemas.contradiction import (
    ClaimReference,
    ContradictionRequest,
)
from backend.app.schemas.verification import (
    VerificationStatus,
)


ELIGIBLE_STATUSES = {
    VerificationStatus.SUPPORTED,
    VerificationStatus.PARTIALLY_SUPPORTED,
}


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def paper_key(claim: ClaimReference) -> tuple[str, str]:
    if claim.doi:
        return ("doi", normalize_text(claim.doi))

    if claim.arxiv_id:
        return (
            "arxiv",
            normalize_text(claim.arxiv_id),
        )

    if claim.source_url:
        return (
            "url",
            claim.source_url.strip(),
        )

    return (
        "title",
        normalize_text(claim.paper_title),
    )


def claim_key(claim: ClaimReference) -> tuple:
    return (
        paper_key(claim),
        claim.page_number,
        claim.chunk_id,
        normalize_text(claim.claim),
    )


def extract_eligible_claims(
    request: ContradictionRequest,
) -> list[ClaimReference]:
    claims = list(request.claims)

    for verified in request.verified_claims:
        if verified.status not in ELIGIBLE_STATUSES:
            continue

        claims.append(
            ClaimReference(
                claim=verified.claim,
                paper_title=verified.paper_title,
                source_url=verified.source_url,
                doi=verified.doi,
                arxiv_id=verified.arxiv_id,
                page_number=verified.page_number,
                chunk_id=verified.chunk_id,
            )
        )

    unique_claims = {}
    for claim in claims:
        unique_claims.setdefault(
            claim_key(claim),
            claim,
        )

    return list(unique_claims.values())


def select_claim_pairs(
    request: ContradictionRequest,
) -> list[tuple[ClaimReference, ClaimReference]]:
    claims = extract_eligible_claims(request)

    pairs = []

    for claim_a, claim_b in combinations(claims, 2):
        if paper_key(claim_a) == paper_key(claim_b):
            continue

        pairs.append((claim_a, claim_b))

        if len(pairs) >= request.max_comparisons:
            break

    return pairs