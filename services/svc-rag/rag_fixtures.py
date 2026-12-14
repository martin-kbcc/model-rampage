from __future__ import annotations

import io
import zipfile
import polars as pl


MSA_CONTRACT_MD = """# Master Enterprise Subscription & Cloud Hosting Agreement (MSA-2026-ACME)

## Section 4. Service Level Agreement (SLA) & Uptime Credits
Production cluster availability is measured monthly across all active enterprise tenants.
The guaranteed Tier-1 Production Uptime SLA is **99.95%** per calendar month.

| Monthly Uptime Percentage | Service Credit Tier | Fee Credit Applied to Next Invoice |
| :--- | :--- | :--- |
| 99.80% to < 99.95% | Minor SLA Breach | 10% of monthly recurring fees |
| 99.50% to < 99.80% | Moderate SLA Breach | 15% of monthly recurring fees |
| Below 99.50% | Critical SLA Breach | 25% of monthly recurring fees |

Customers must submit credit claims within 30 calendar days of month-end close.

## Section 9. Data Sovereignty, Air-Gap Privacy & Security Incident Notification
All customer records, invoices, and embeddings remain strictly inside the customer VPC.
In the event of a confirmed unauthorized data access or cybersecurity incident, Vendor must notify Customer **within 12 hours** of detection via encrypted notice to `security-ops@acme-corp.internal` and deliver a root-cause remediation report within 72 hours.

## Section 14. Governing Law & Dispute Arbitration
This Agreement is governed by the laws of Chile, with binding commercial arbitration seated at the **Santiago Chamber of Commerce (CAM Santiago)**.
"""

COLD_CHAIN_SOP_TXT = """STANDARD OPERATING PROCEDURE: SOP-CC-404 (BIOLOGICS COLD-CHAIN STORAGE)
Effective Date: 2026-02-01 | Facility: Distribution Hub South

1. Thermal Envelope
All biologic vials in Vaults A, B, and Bay 3 must be maintained strictly between +2.0 C and +8.0 C.

2. Thermal Excursion & Quarantine Grace Threshold
If any vault or bay temperature rises above +8.5 C for continuously longer than 18 minutes, the shift supervisor must immediately lock the inventory batch and file Mandatory Lot Quarantine Form QF-88B before quality release.
Excursions lasting 18 minutes or less where product is transferred to an operational backup vault (+2.0 C to +8.0 C) do NOT require quarantine disposal, provided transfer timestamps are logged.

3. Preventive Generator & Compressor Checks
Auxiliary diesel backup generators and chiller bearings must undergo load testing every Thursday at 06:00 UTC.
"""

HR_DISTRACTOR_MD = """# Global Employee Travel, Lodging & Per-Diem Reimbursement Policy (HR-2026)

## Section 2. Meal & Hotel Allowances
Employees traveling on approved client visits may claim up to $95 per day for meals and incidentals without itemized receipts under $25.
International hotel bookings exceeding $280 per night require VP pre-approval at least 48 hours prior to departure.

## Section 5. Expense Submission Deadlines
All travel reimbursement claims must be submitted in the ERP portal within 21 days of trip completion. Late submissions forfeit expedited direct-deposit payout.
"""

IT_DISTRACTOR_MD = """# Corporate Workstation & YubiKey Hardware Refresh Policy (IT-SEC-109)

## Section 1. Standard 36-Month Refresh Cycle
Engineering laptops (64 GB RAM developer profile) and field tablets are eligible for hardware replacement after 36 months of active lease service.
Lost or damaged hardware keys must be reported to the IT Helpdesk within 24 hours so SSO tokens can be rotated.
"""


def build_whisper_incident_transcript_parquet() -> bytes:
    """Simulates a real `audio_events.parquet` artifact produced by `svc-audio` (:3010) Whisper-v3-Turbo + CLAP."""
    df = pl.DataFrame(
        [
            {
                "segment_id": 1,
                "record_type": "speech",
                "start_s": 0.4,
                "end_s": 7.8,
                "duration_s": 7.4,
                "speaker": "Speaker_1 (Ch-L)",
                "transcript": "Control room dispatch, we just got an automated alert on Cold Storage Bay 3. What is your status on the floor?",
                "word_count": 21,
                "language": "en",
                "acoustic_label": "Human Speech",
                "anomaly_prob": 0.05,
                "is_anomalous": False,
                "rms_db": -18.4,
            },
            {
                "segment_id": 2,
                "record_type": "acoustic_event",
                "start_s": 8.0,
                "end_s": 10.5,
                "duration_s": 2.5,
                "speaker": "ACOUSTIC_SENSOR",
                "transcript": "[Acoustic Fault Detected: loud emergency alarm siren or piercing warning buzzer]",
                "word_count": 0,
                "language": "en",
                "acoustic_label": "loud emergency alarm siren or piercing warning buzzer",
                "anomaly_prob": 0.91,
                "is_anomalous": True,
                "rms_db": -11.2,
            },
            {
                "segment_id": 3,
                "record_type": "speech",
                "start_s": 11.0,
                "end_s": 22.6,
                "duration_s": 11.6,
                "speaker": "Speaker_2 (Ch-R)",
                "transcript": "Bay 3 chiller compressor tripped on bearing overheat code E-407. Our crew moved all 140 vials of Lot BIO-992 into Auxiliary Vault B within 11 minutes.",
                "word_count": 26,
                "language": "en",
                "acoustic_label": "Human Speech",
                "anomaly_prob": 0.08,
                "is_anomalous": False,
                "rms_db": -17.9,
            },
        ]
    )
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def build_enterprise_knowledge_pack_zip() -> bytes:
    """Packages contracts, cold-chain SOPs, Whisper call transcript Parquet, and HR/IT distractors into one `.zip`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Master_Enterprise_MSA_2026.md", MSA_CONTRACT_MD.encode("utf-8"))
        zf.writestr("Warehouse_ColdChain_SOP_v4.txt", COLD_CHAIN_SOP_TXT.encode("utf-8"))
        zf.writestr("Bay3_Incident_Call_Transcript.parquet", build_whisper_incident_transcript_parquet())
        zf.writestr("HR_Travel_Expense_Policy.md", HR_DISTRACTOR_MD.encode("utf-8"))
        zf.writestr("IT_Laptop_Refresh_Guide.md", IT_DISTRACTOR_MD.encode("utf-8"))
    return buf.getvalue()
