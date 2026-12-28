"""
The demo case. Every company, person, and figure here is invented.

The research script follows one question about one invented client, and its figures all derive from
WEEKLY_CBM and the rates below, so the finished report adds up.
"""

from __future__ import annotations

NOTICE = "Synthetic demo data. No real company or shipment is described."

COMPANY = "Kestrel Quay Logistics"
USER_NAME = "Mara Lind"
USER_ROLE = "Commercial manager"
USER_EMAIL = "mara@kestrelquay.example"

QUESTION = (
    "Should we offer Tidewell Homeware a fixed weekly container instead of booking each shipment as LCL?"
)

# Nothing in the invented workspace covers this, so the Ask page can show what it does then.
UNANSWERABLE = "What do we charge for storage in Hamburg?"

NOTES = (
    "Tidewell Homeware ships from Ningbo to Rotterdam most weeks. On a call they raised late deliveries and "
    "asked for a fixed arrival day. Their warehouse holds about ten days of stock."
)

WEEKLY_CBM = [26, 22, 25, 24, 27, 21, 25, 26, 20, 24, 27, 22, 23]
LCL_PER_CBM = 118
WEEKLY_BOX = 2_710  # 20-foot container 2,450 + consolidation handling 260
FORTNIGHTLY_BOX = 4_240  # 40-foot container 3,900 + consolidation handling 340

DOC_LOG = "Tidewell shipment log, Q3"
DOC_RATES = "Kestrel Quay rate card, Ningbo–Rotterdam"
DOC_LATE = "Late delivery review, Q3"
DOC_SAMPLE = "Booking error sample, 50 orders"
DOC_INTERVIEWS = "Interviews with two operators"
DOC_CALL = "Client record: Tidewell Homeware"

# `days` is how long ago each one was last updated.
DOCUMENTS: list[dict] = [
    {
        "slug": "tidewell-shipment-log",
        "days": 16,
        "title": DOC_LOG,
        "page": 2,
        "keywords": "tidewell volume weekly cbm shipment log steady fill container lcl",
        "content": "39 LCL shipments Ningbo–Rotterdam over 13 weeks, 312 cbm in total. Weekly volume (cbm): "
        + ", ".join(map(str, WEEKLY_CBM))
        + ". Billed at EUR 118 per cbm door to door.",
    },
    {
        "slug": "rate-card-ningbo-rotterdam",
        "days": 27,
        "title": DOC_RATES,
        "page": 1,
        "keywords": "rate card cost price option container 20-foot 40-foot consolidation handling",
        "content": "20-foot container, door to door: EUR 2,450. Consolidation handling: EUR 260 per box. "
        "40-foot high cube: EUR 3,900, handling EUR 340. Planning capacity: 28 cbm (20-foot), 68 cbm (40-foot). "
        "LCL: EUR 118 per cbm.",
    },
    {
        "slug": "late-delivery-review",
        "days": 9,
        "title": DOC_LATE,
        "page": 1,
        "keywords": "late delivery deliveries delay cause cut-off customs reason why",
        "content": "11 of 39 Tidewell shipments arrived after the promised date. Causes: missed the shared-container "
        "cut-off (8), customs document hold (2), port congestion (1).",
    },
    {
        "slug": "booking-error-sample",
        "days": 21,
        "title": DOC_SAMPLE,
        "page": 1,
        "keywords": "booking bookings error errors sample mistyped reference wrong dispatch",
        "content": "50 bookings from one fortnight, compared with what was dispatched. Six had an error found only "
        "after dispatch: mistyped container number (3), missing customer reference (1), delivery date before "
        "pickup (1), wrong goods description (1).",
    },
    {
        "slug": "operator-interviews",
        "days": 22,
        "title": DOC_INTERVIEWS,
        "page": 1,
        "keywords": "operator operators interview interviews retyping retype minutes hours emails",
        "content": "Two operators, interviewed separately. Both put retyping one booking email at about eight "
        "minutes. About 60 arrive each week. Neither was timed, so this is an estimate.",
    },
]

PLAN = {
    "title": "Weekly container for Tidewell Homeware",
    "objective": "Decide whether a fixed weekly container beats per-shipment LCL for Tidewell, and on what terms.",
    "background": "Tidewell ships from Ningbo to Rotterdam most weeks and has raised late deliveries twice. "
    "A fixed container could solve that, but only if their volume holds up.",
    "expected_deliverable": "A short recommendation with the cost of each option, the volume it depends on, "
    "and terms for a pilot.",
    "frameworks": ["Options comparison", "Break-even analysis"],
    "tasks": [
        {
            "task_id": "task_1",
            "question": "How steady is Tidewell's weekly volume, and would it fill a container?",
            "data_sources": ["company_db"],
            "priority": "high",
        },
        {
            "task_id": "task_2",
            "question": "Why were Tidewell's deliveries late last quarter?",
            "data_sources": ["company_db"],
            "priority": "high",
        },
        {
            "task_id": "task_3",
            "question": "What would each service option cost at current volumes?",
            "data_sources": ["company_db"],
            "priority": "high",
        },
        {
            "task_id": "task_4",
            "question": "What has Tidewell told us it needs from a new service?",
            "data_sources": ["crm"],
            "priority": "medium",
        },
    ],
}

# First attempt at task_2. The reviewer sends it back, as a real one would.
WEAK_FINDING = {
    "answer": "11 of Tidewell's 39 shipments were late last quarter.",
    "evidence": ["11 of 39 shipments arrived after the promised date"],
    "sources": [DOC_LATE],
    "confidence": "low",
    "gaps": "Causes not established.",
}
CRITIQUE = "This says how many were late, not why. Find the cause of each late delivery."

FINDINGS: dict[str, dict] = {
    "steady": {
        "answer": "Tidewell shipped 312 cbm over 13 weeks, an average of 24 cbm a week. Volume ranged from 20 to "
        "27 cbm. A 20-foot container holds about 28 cbm, so the average week fills 86% of one, and no week "
        "would have overflowed it.",
        "evidence": [
            "312 cbm over 13 weeks",
            "Range 20–27 cbm",
            "Planning capacity of a 20-foot container: 28 cbm",
        ],
        "sources": [DOC_LOG, DOC_RATES],
        "confidence": "high",
        "gaps": "One quarter only. The log does not cover the pre-Christmas peak.",
    },
    "late": {
        "answer": "11 of 39 shipments (28%) were late. Eight of the 11 missed the cut-off for a shared LCL container. "
        "Two were held for customs documents and one by port congestion. A container reserved for Tidewell "
        "removes the shared cut-off, but not the other three causes.",
        "evidence": ["8 of 11 missed the shared-container cut-off", "2 customs holds", "1 port congestion"],
        "sources": [DOC_LATE],
        "confidence": "high",
        "gaps": "",
    },
    "cost": {
        "answer": "At 24 cbm a week, LCL costs EUR 2,832. A weekly 20-foot container costs EUR 2,710, which is 4% "
        "less. A fortnightly 40-foot container works out at EUR 2,120 a week, 25% less. The weekly container "
        "breaks even with LCL at 23 cbm, and four of the last 13 weeks were below that.",
        "evidence": [
            "LCL: 24 cbm × EUR 118 = EUR 2,832",
            "Weekly 20-foot: EUR 2,450 + EUR 260 = EUR 2,710",
            "Fortnightly 40-foot: EUR 4,240 / 2 = EUR 2,120",
        ],
        "sources": [DOC_RATES, DOC_LOG],
        "confidence": "high",
        "gaps": "Rates exclude peak-season surcharges.",
    },
    "needs": {
        "answer": "Tidewell cares more about a fixed arrival day than about price. Their warehouse holds about ten "
        "days of stock, so a missed week shows up on shelves. They asked for a service they can plan staff "
        "around.",
        "evidence": ["Warehouse holds about ten days of stock", "Asked for a fixed arrival day"],
        "sources": [DOC_CALL],
        "confidence": "medium",
        "gaps": "Based on one call with their operations lead.",
    },
    "low_week": {
        "answer": "In the lightest week last quarter (20 cbm), a fixed container would have cost EUR 350 more than LCL "
        "(EUR 2,710 against EUR 2,360). Across the four weeks below break-even, the extra cost comes to "
        "EUR 810 in total.",
        "evidence": ["20 cbm × EUR 118 = EUR 2,360", "Four weeks below 23 cbm: 22, 21, 20, 22"],
        "sources": [DOC_LOG, DOC_RATES],
        "confidence": "high",
        "gaps": "",
    },
}

FOLLOW_UP_TASK = {
    "task_id": "task_5",
    "question": "What does a fixed container cost us in a low-volume week?",
    "data_sources": ["company_db"],
    "priority": "high",
}

DISCOVERIES = {
    "summary": "A weekly container fits Tidewell's volume, but the reason to offer it is reliability, not price. "
    "It saves only 4% at average volume, and costs more than LCL in a light week. What it does fix is "
    "the cause of most late deliveries: eight of the 11 late shipments missed a shared container's "
    "cut-off.\n\nA fortnightly 40-foot container is far cheaper, at 25% below LCL. It also asks Tidewell "
    "to wait up to a week longer between arrivals, with only ten days of stock on hand.",
    "key_discoveries": [
        "Average volume of 24 cbm a week fills 86% of a 20-foot container",
        "8 of 11 late deliveries came from missing a shared LCL cut-off",
        "The weekly container breaks even at 23 cbm; four of 13 weeks fell short",
        "Tidewell wants a fixed arrival day more than a lower price",
    ],
    "open_questions": [
        "How much does volume rise before Christmas?",
        "Would Tidewell accept a minimum volume?",
    ],
    "intelligent_follow_ups": [
        "What does a fixed container cost us in a low-volume week?",
        "Could another client share the space in light weeks?",
    ],
    "recommended_next_steps": ["Write up the options with a break-even point", "Propose pilot terms"],
}

REPORT_TITLE = "A fixed weekly container for Tidewell Homeware"
REPORT_SUMMARY = (
    "Offer Tidewell a reserved 20-foot container every week for an eight-week pilot, with a 23 cbm minimum. "
    "It addresses the cause of eight of last quarter's 11 late deliveries at roughly today's cost."
)

# (title, content). Citations follow the order sources are first seen: log, rates, late review, client record.
SECTIONS: list[tuple[str, str]] = [
    (
        "Recommendation",
        "Offer Tidewell a **reserved 20-foot container every week** from Ningbo to Rotterdam, as an eight-week pilot "
        "with a minimum of 23 cbm a week.\n\n"
        "The case rests on reliability. Eight of last quarter's 11 late deliveries missed the cut-off for a shared "
        "container [3], and a reserved one has no shared cut-off to miss. Price is close to neutral: EUR 2,710 a "
        "week against EUR 2,832 for LCL at average volume [2].\n\n"
        "> The minimum matters. Below 23 cbm the container costs more than LCL, and four of the last 13 weeks were "
        "below it.",
    ),
    (
        "What the shipment record shows",
        "Tidewell sent 39 shipments over 13 weeks, 312 cbm in total [1]. That is 24 cbm in an average week, or 86% of "
        "a 20-foot container's planning capacity of 28 cbm [2]. The lightest week was 20 cbm and the heaviest 27, "
        "so every week would have fitted in one box.\n\n"
        "### Why deliveries were late\n\n"
        "| Cause | Late shipments | Fixed by a reserved container |\n"
        "|:--|--:|:--|\n"
        "| Missed shared-container cut-off | 8 | Yes |\n"
        "| Customs document hold | 2 | No |\n"
        "| Port congestion | 1 | No |\n"
        "| **Total** | **11 of 39** | **8 of 11** |\n\n"
        "The two customs holds need a separate fix: a document check before cargo reaches the port.",
    ),
    (
        "Options compared",
        "| Option | Cost per week | Against LCL | Gap between arrivals |\n"
        "|:--|--:|--:|:--|\n"
        "| LCL, as today | EUR 2,832 | – | Varies |\n"
        "| Weekly 20-foot container | EUR 2,710 | 4% less | 7 days, fixed |\n"
        "| Fortnightly 40-foot container | EUR 2,120 | 25% less | 14 days, fixed |\n\n"
        "Costs are at 24 cbm a week, from the current rate card [2].\n\n"
        "The fortnightly container is the cheapest by a distance, and the wrong place to start. Tidewell's warehouse "
        "holds about ten days of stock [4], so a 14-day gap between arrivals would leave shelves short. It is worth "
        "revisiting if they add storage.",
    ),
    (
        "Pilot terms",
        "1. **Length:** eight weeks, starting with the first sailing after agreement.\n"
        "2. **Service:** one 20-foot container a week, with a fixed arrival day.\n"
        "3. **Minimum:** 23 cbm a week. Below that, Tidewell chooses between paying for the full container and "
        "moving that week to LCL.\n"
        "4. **Measure:** share of shipments arriving on the promised day. Last quarter it was 28 of 39, or 72%.\n"
        "5. **Review:** at week eight, compare on-time share and cost with last quarter.",
    ),
    (
        "What we do not know",
        "- **Peak volume.** The record covers one quarter and does not include the pre-Christmas weeks. If volume "
        "passes 28 cbm, the overflow would need LCL space.\n"
        "- **Surcharges.** The rate card excludes peak-season surcharges [2]. These would affect both options.\n"
        "- **Appetite for a minimum.** Tidewell asked for a fixed arrival day on one call [4]. They have not been "
        "asked about a volume commitment.",
    ),
]

METADATA = {
    "title": REPORT_TITLE,
    "topic_tags": ["sea-freight", "service-design", "pricing"],
    "project_name": "Tidewell weekly container",
    "executive_summary": REPORT_SUMMARY,
    "frameworks_used": ["Options comparison", "Break-even analysis"],
}

EARLIER_REPORT = {
    "title": "Where booking emails cost us time",
    "summary": "Retyping booking emails takes about eight hours a week. Checking container numbers and dates "
    "automatically would catch most of the errors we now find after dispatch.",
    "tags": ["operations", "order-intake"],
    "content": """# Where booking emails cost us time

## Summary

We receive about 60 booking emails a week and retype each one into the transport system. At eight minutes each, that is **eight hours a week**. In a sample of 50 bookings, six had an error that was only found after dispatch.

> Most of these errors are ones a computer can catch: a mistyped container number, a delivery date before the pickup date, a missing reference.

## What we sampled

| Error found after dispatch | Count in 50 bookings | Could a rule catch it? |
|:--|--:|:--|
| Mistyped container number | 3 | Yes, by its check digit |
| Missing customer reference | 1 | Yes |
| Delivery date before pickup | 1 | Yes |
| Wrong goods description | 1 | No |
| **Total** | **6** | **5 of 6** |

## Recommendation

1. Read the fields from each email automatically, and keep the original beside them.
2. Check every field against fixed rules before anything reaches the transport system.
3. Send anything doubtful to a person, with the reason it was held.

## Limits

The sample is 50 bookings from one fortnight. The eight-minute figure is an estimate from two operators, not a timed study.

## Sources

1. Booking error sample, 50 orders
2. Interviews with two operators
""",
}

# What the scripted model adds to Mara's profile once the session is over.
LEARNED_PROJECT = "Project: a fixed weekly container for Tidewell Homeware"

MEMORY = {
    "user_profile": f"Name: {USER_NAME}\nRole: {USER_ROLE} at {COMPANY}\nStyle: direct, wants the recommendation "
    "first\nCurrent focus: moving regular LCL clients onto fixed services",
    "company_profile": f"Company: {COMPANY}\nIndustry: freight forwarding, sea and road\nMain lane: Ningbo–Rotterdam\n"
    "Terms used here: LCL (shared container), cbm (cubic metres), cut-off (last time cargo is accepted)",
    "user_preferences": "- Reports as PDF, under six pages\n- Show the arithmetic behind any cost\n"
    "- Say plainly what is not known\n- Prefers tables to charts",
    "episodic_memory": "- Reviewed how booking emails are handled. Retyping takes about eight hours a week.\n"
    "- Tidewell raised late deliveries on a call and asked for a fixed arrival day.",
}

ORDERS: list[tuple[str, str]] = [
    (
        "Booking request BC-2291",
        """From: Jonas Brannock <jonas@brannockcycles.example>
Subject: Booking request BC-2291

Hi team,

Please book the following for us.

Customer: Brannock Cycles
Our ref: BC-2291
Pickup: Taichung, Taiwan on {d10}
Deliver to: Rotterdam, Netherlands by {d45}
Goods: bicycle frames, 14 pallets
Gross weight: 6,240 kg
Container: KQLU6011678
Terms: FOB

Thanks,
Jonas""",
    ),
    (
        "Order TW-0874 Ningbo",
        """From: Priya Raman <priya@tidewell.example>
Subject: Order TW-0874 Ningbo

Hello,

Next one for the usual lane.

Customer: Tidewell Homeware
Our ref: TW-0874
Pickup: Ningbo, China on {d7}
Deliver to: Rotterdam, Netherlands by {d42}
Goods: glassware, 22 pallets
Gross weight: 9,850 kg
Container: KQLU4310989
Terms: FCA

Priya""",
    ),
    (
        "Reefer load, urgent",
        """From: Dan Okoro <dan@oakmere.example>
Subject: Reefer load, urgent

Morning,

Customer: Oakmere Cold Foods
Pickup: Aalborg, Denmark on {d9}
Deliver to: Utrecht, Netherlands by {d5}
Goods: frozen vegetables, 18 pallets
Gross weight: 14,400 kg
Terms: DAP

Reference to follow. Can you confirm today?

Dan""",
    ),
]

DISCOVERY_NOTE = (
    "Call with Priya Raman (operations lead). Late arrivals are the main complaint. Their warehouse holds about ten "
    "days of stock, so a missed week shows up on shelves. She wants a fixed arrival day she can plan staff around. "
    "Price matters less. We will send a proposal for a fixed weekly service."
)
