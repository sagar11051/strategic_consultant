"""
CRM connectors.

A connector reads companies and contacts, and adds notes. It never edits or deletes a CRM record. To
support another CRM, implement the `CRM` protocol and return it from `get_crm`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import escape
from typing import Protocol

import httpx

from strategic_analyst.settings import get_settings


@dataclass(frozen=True)
class CRMContact:
    id: str
    name: str
    email: str = ""
    title: str = ""


@dataclass(frozen=True)
class CRMCompany:
    id: str
    name: str
    domain: str = ""
    industry: str = ""
    location: str = ""
    contacts: list[CRMContact] = field(default_factory=list)


class CRM(Protocol):
    name: str

    async def list_companies(self) -> list[CRMCompany]: ...

    async def add_note(self, company_id: str, text: str) -> str:
        """Add a note to a company's timeline. Returns the note's id."""
        ...


class HubSpotCRM:
    """
    HubSpot, on the dated 2026-09 API. (v1-v3 paths are being retired.)

    Token scopes: crm.objects.companies.read, crm.objects.contacts.read, crm.objects.contacts.write.
    """

    name = "HubSpot"
    _OBJECTS = "https://api.hubapi.com/crm/objects/2026-09"
    _NOTE_TO_COMPANY = 190
    _MAX_PAGES = 10

    def __init__(self, token: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._token, self._transport = token, transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={"Authorization": f"Bearer {self._token}"},
            timeout=20,
            transport=self._transport or httpx.AsyncHTTPTransport(retries=2),
        )

    async def _all(self, client: httpx.AsyncClient, kind: str, params: dict) -> list[dict]:
        rows: list[dict] = []
        after = None
        for _ in range(self._MAX_PAGES):
            page = {**params, "limit": 100, **({"after": after} if after else {})}
            response = await client.get(f"{self._OBJECTS}/{kind}", params=page)
            response.raise_for_status()
            body = response.json()
            rows += body.get("results", [])
            after = body.get("paging", {}).get("next", {}).get("after")
            if not after:
                break
        return rows

    async def list_companies(self) -> list[CRMCompany]:
        async with self._client() as client:
            companies = await self._all(
                client, "companies", {"properties": "name,domain,industry,city,country"}
            )
            people = await self._all(
                client,
                "contacts",
                {"properties": "firstname,lastname,email,jobtitle", "associations": "companies"},
            )

        by_company: dict[str, list[CRMContact]] = {}
        for row in people:
            p = {k: v or "" for k, v in row["properties"].items()}
            contact = CRMContact(
                id=row["id"],
                name=f"{p.get('firstname', '')} {p.get('lastname', '')}".strip() or p.get("email", ""),
                email=p.get("email", ""),
                title=p.get("jobtitle", ""),
            )
            links = row.get("associations", {}).get("companies", {}).get("results", [])
            for company_id in {str(link["id"]) for link in links}:
                by_company.setdefault(company_id, []).append(contact)

        result = []
        for row in companies:
            p = {k: v or "" for k, v in row["properties"].items()}
            result.append(
                CRMCompany(
                    id=row["id"],
                    name=p.get("name") or p.get("domain") or f"Company {row['id']}",
                    domain=p.get("domain", ""),
                    industry=p.get("industry", "").replace("_", " ").capitalize(),
                    location=", ".join(x for x in (p.get("city", ""), p.get("country", "")) if x),
                    contacts=by_company.get(row["id"], []),
                )
            )
        return result

    async def add_note(self, company_id: str, text: str) -> str:
        async with self._client() as client:
            response = await client.post(
                f"{self._OBJECTS}/notes",
                json={
                    "properties": {
                        "hs_timestamp": datetime.now(UTC).isoformat(),
                        "hs_note_body": escape(text).replace("\n", "<br>")[:65_000],
                    },
                    "associations": [
                        {
                            "to": {"id": company_id},
                            "types": [
                                {
                                    "associationCategory": "HUBSPOT_DEFINED",
                                    "associationTypeId": self._NOTE_TO_COMPANY,
                                }
                            ],
                        }
                    ],
                },
            )
            response.raise_for_status()
            return str(response.json()["id"])


def get_crm() -> CRM | None:
    """The connected CRM, or None."""
    settings = get_settings()
    if settings.demo:
        from strategic_analyst.demo.crm import DemoCRM

        return DemoCRM()
    return HubSpotCRM(settings.hubspot_token) if settings.hubspot_token else None
