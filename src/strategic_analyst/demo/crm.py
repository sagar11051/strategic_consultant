"""A pretend CRM, so syncing and note logging can be tried without an account."""

from __future__ import annotations

from strategic_analyst.integrations.crm import CRMCompany, CRMContact


class DemoCRM:
    name = "Demo CRM"

    async def list_companies(self) -> list[CRMCompany]:
        return [
            CRMCompany(
                "demo-1",
                "Tidewell Homeware",
                "tidewell.example",
                "Homeware importer",
                "Rotterdam, Netherlands",
                [CRMContact("p1", "Priya Raman", "priya@tidewell.example", "Operations lead")],
            ),
            CRMCompany(
                "demo-2",
                "Brannock Cycles",
                "brannockcycles.example",
                "Bicycle maker",
                "Ghent, Belgium",
                [CRMContact("p2", "Jonas Brannock", "jonas@brannockcycles.example", "Owner")],
            ),
            CRMCompany(
                "demo-3",
                "Oakmere Cold Foods",
                "oakmere.example",
                "Frozen food distributor",
                "Utrecht, Netherlands",
                [CRMContact("p3", "Dan Okoro", "dan@oakmere.example", "Transport planner")],
            ),
            CRMCompany(
                "demo-4",
                "Solvane Packaging",
                "solvane.example",
                "Packaging supplier",
                "Eindhoven, Netherlands",
                [CRMContact("p4", "Ines Maduro", "ines@solvane.example", "Purchasing manager")],
            ),
        ]

    async def add_note(self, company_id: str, text: str) -> str:
        return f"demo-note-{company_id}"
