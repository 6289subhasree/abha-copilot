"""
ABHA Health Record Copilot — Backend
=====================================
FastAPI backend that:
  1. Parses a FHIR R4 Bundle (patient records)
  2. Sends structured data to Gemini (LLM)
  3. Returns a 5-part clinical summary as JSON

Run:
    pip install -r requirements.txt
    GEMINI_API_KEY=your_key_here uvicorn app:app --reload --port 8000
"""

import json
import os
from datetime import date
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from groq import Groq


# ─────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────

class SummarizeRequest(BaseModel):
    fhir_bundle: dict


# ─────────────────────────────────────────────
# FHIR R4 Bundle Parser
# ─────────────────────────────────────────────

def parse_fhir_bundle(bundle: dict) -> dict:
    """
    Extract clinical data from a FHIR R4 Bundle dict.
    Returns a structured Python dict ready for the LLM prompt.
    """
    entries = bundle.get("entry", [])

    patient = {}
    conditions = []
    medications = []
    observations = []
    encounters = []

    for entry in entries:
        resource = entry.get("resource", {})
        rtype = resource.get("resourceType", "")

        # ── Patient ──────────────────────────────────────
        if rtype == "Patient":
            names = resource.get("name", [{}])
            name_obj = names[0] if names else {}
            given = " ".join(name_obj.get("given", []))
            family = name_obj.get("family", "")
            patient = {
                "id":        resource.get("id", ""),
                "name":      f"{given} {family}".strip() or "Unknown",
                "birthDate": resource.get("birthDate", ""),
                "gender":    resource.get("gender", "unknown"),
            }

        # ── Condition (diagnosis) ─────────────────────────
        elif rtype == "Condition":
            code_obj = resource.get("code", {})
            codings  = code_obj.get("coding", [{}])
            coding   = codings[0] if codings else {}
            status_codings = (
                resource.get("clinicalStatus", {})
                        .get("coding", [{}])
            )
            conditions.append({
                "name":      coding.get("display") or code_obj.get("text", "Unknown"),
                "code":      coding.get("code", ""),
                "onsetDate": resource.get("onsetDateTime", "")
                             or resource.get("onsetPeriod", {}).get("start", ""),
                "status":    status_codings[0].get("code", "unknown") if status_codings else "unknown",
            })

        # ── MedicationRequest ─────────────────────────────
        elif rtype == "MedicationRequest":
            med_cc   = resource.get("medicationCodeableConcept", {})
            codings  = med_cc.get("coding", [{}])
            coding   = codings[0] if codings else {}
            dosage   = resource.get("dosageInstruction", [{}])
            dosage   = dosage[0] if dosage else {}
            medications.append({
                "name":       coding.get("display") or med_cc.get("text", "Unknown"),
                "dosage":     dosage.get("text", ""),
                "authoredOn": resource.get("authoredOn", ""),
                "status":     resource.get("status", "unknown"),
            })

        # ── Observation (lab / vital) ─────────────────────
        elif rtype == "Observation":
            code_obj  = resource.get("code", {})
            codings   = code_obj.get("coding", [{}])
            coding    = codings[0] if codings else {}
            vq        = resource.get("valueQuantity", {})
            ref_range = resource.get("referenceRange", [{}])
            ref_range = ref_range[0] if ref_range else {}
            interp    = resource.get("interpretation", [{}])
            interp    = interp[0] if interp else {}
            interp_codings = interp.get("coding", [{}])
            interp_code    = interp_codings[0].get("code", "") if interp_codings else ""
            observations.append({
                "name":          coding.get("display") or code_obj.get("text", "Unknown"),
                "value":         vq.get("value", resource.get("valueString", "")),
                "unit":          vq.get("unit", ""),
                "date":          resource.get("effectiveDateTime", ""),
                "refRangeLow":   ref_range.get("low",  {}).get("value", ""),
                "refRangeHigh":  ref_range.get("high", {}).get("value", ""),
                "interpretation": interp_code,
            })

        # ── Encounter ─────────────────────────────────────
        elif rtype == "Encounter":
            type_list = resource.get("type", [{}])
            type_obj  = type_list[0] if type_list else {}
            type_codings = type_obj.get("coding", [{}])
            type_display = type_codings[0].get("display", "Visit") if type_codings else "Visit"
            encounters.append({
                "type":   type_display,
                "date":   resource.get("period", {}).get("start", ""),
                "status": resource.get("status", ""),
            })

    # Calculate patient age from birthDate
    age = ""
    if patient.get("birthDate"):
        try:
            bd = date.fromisoformat(patient["birthDate"])
            today = date.today()
            age = str(today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day)))
        except Exception:
            age = ""

    return {
        "patient":      patient,
        "age":          age,
        "conditions":   conditions,
        "medications":  medications,
        "observations": observations,
        "encounters":   encounters,
    }


# ─────────────────────────────────────────────
# LLM Prompt Chain (Claude via Anthropic SDK)
# ─────────────────────────────────────────────

def generate_clinical_summary(patient_data: dict) -> dict:
    """
    Send structured patient data to Gemini and get back
    a validated 5-part clinical summary as a Python dict.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable is not set. "
            "Set it before starting the server."
        )

    client = Groq(api_key=api_key)
    data_text = json.dumps(patient_data, indent=2)

    system_prompt = (
        "You are a clinical AI assistant helping doctors quickly understand patient "
        "health records. You analyse structured FHIR patient data and generate concise, "
        "accurate clinical summaries.\n"
        "Rules:\n"
        "- Always respond with valid JSON only. No text outside the JSON object.\n"
        "- Do NOT make a diagnosis.\n"
        "- Do NOT prescribe medications.\n"
        "- Only summarise existing records and suggest evidence-based follow-up actions.\n"
        "- Flag lab values as abnormal only if they are outside the stated reference range "
        "or marked with interpretation code H/L/HH/LL/CRITICAL."
    )

    user_prompt = f"""Analyse this patient's FHIR health record and generate a structured clinical summary.

Patient Data (JSON):
{data_text}

Return ONLY a JSON object with exactly these five keys:

{{
  "medical_history": "<3-4 sentence narrative covering past & current conditions, key procedures, and significant encounters>",
  "chronic_diseases": ["<disease 1>", "<disease 2>", "..."],
  "medication_timeline": [
    {{"name": "<drug name>", "dosage": "<dosage>", "start_date": "<YYYY-MM-DD>", "status": "<active|stopped|unknown>"}}
  ],
  "abnormal_labs": [
    {{"test": "<test name>", "value": "<value with unit>", "reference_range": "<low-high unit>", "flag": "<HIGH|LOW|CRITICAL>"}}
  ],
  "follow_up_recommendations": ["<action 1>", "<action 2>", "..."]
}}

Order medication_timeline with most recent first.
Only include truly abnormal labs (outside reference range).
Keep follow_up_recommendations specific and non-diagnostic (e.g. "Schedule HbA1c recheck in 3 months")."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=2048,
        temperature=0.2,
    )
    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if model wrapped the JSON
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw.strip())


# ─────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────

app = FastAPI(
    title="ABHA Health Record Copilot",
    description="AI-powered clinical summarisation for ABHA-linked FHIR records",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/summarize")
async def summarize_patient(request: SummarizeRequest):
    """
    Accepts a FHIR R4 Bundle JSON and returns a 5-part clinical summary.
    """
    try:
        patient_data = parse_fhir_bundle(request.fhir_bundle)
        summary      = generate_clinical_summary(patient_data)

        # Attach basic patient demographics to the response
        p = patient_data.get("patient", {})
        summary["patient_name"]   = p.get("name", "Unknown Patient")
        summary["patient_age"]    = patient_data.get("age", "Unknown")
        summary["patient_gender"] = p.get("gender", "Unknown").capitalize()

        return {"status": "success", "data": summary}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=502, detail=f"LLM returned invalid JSON: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sample-patient")
async def get_sample_patient():
    """Return a synthetic demo FHIR patient bundle (Arjun Sharma, 59M)."""
    return SAMPLE_FHIR_BUNDLE

@app.get("/api/sample-patient/{patient_id}")
async def get_sample_patient_by_id(patient_id: int):
    """Return one of several synthetic demo FHIR patient bundles."""
    patients = {
        1: SAMPLE_FHIR_BUNDLE,
        2: SAMPLE_FHIR_BUNDLE_2,
        3: SAMPLE_FHIR_BUNDLE_3,
        4: SAMPLE_FHIR_BUNDLE_4,
        5: SAMPLE_FHIR_BUNDLE_5,
        6: SAMPLE_FHIR_BUNDLE_6,
        7: SAMPLE_FHIR_BUNDLE_7,
        8: SAMPLE_FHIR_BUNDLE_8,
        9: SAMPLE_FHIR_BUNDLE_9,
        10: SAMPLE_FHIR_BUNDLE_10,
    }
    if patient_id not in patients:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patients[patient_id]


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the copilot web UI."""
    ui_path = os.path.join(os.path.dirname(__file__), "index.html")
    if not os.path.exists(ui_path):
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    with open(ui_path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


# ─────────────────────────────────────────────
# Synthetic Demo Patient (Synthea-style FHIR R4)
# ─────────────────────────────────────────────

SAMPLE_FHIR_BUNDLE = {
    "resourceType": "Bundle",
    "type": "collection",
    "entry": [
        # ── Patient ──────────────────────────────────
        {"resource": {
            "resourceType": "Patient",
            "id": "pt-arjun-001",
            "name": [{"given": ["Arjun"], "family": "Sharma"}],
            "birthDate": "1967-03-15",
            "gender": "male",
        }},

        # ── Conditions ───────────────────────────────
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Type 2 Diabetes Mellitus"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2015-06-10",
        }},
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Essential Hypertension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2013-02-20",
        }},
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Hypothyroidism"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2018-09-05",
        }},
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Right Knee Osteoarthritis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2021-04-12",
        }},
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Dyslipidaemia"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2016-01-10",
        }},
        {"resource": {
            "resourceType": "Condition",
            "code": {"coding": [{"display": "Acute Appendicitis (resolved, appendicectomy 2003)"}]},
            "clinicalStatus": {"coding": [{"code": "resolved"}]},
            "onsetDateTime": "2003-07-18",
        }},

        # ── Medications ──────────────────────────────
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Metformin 500mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily with meals"}],
            "authoredOn": "2015-06-15",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Glimepiride 2mg"},
            "dosageInstruction": [{"text": "1 tablet once daily before breakfast"}],
            "authoredOn": "2019-03-10",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Amlodipine 5mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2013-03-01",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Telmisartan 40mg"},
            "dosageInstruction": [{"text": "1 tablet once daily in the morning"}],
            "authoredOn": "2020-06-15",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Levothyroxine 50mcg"},
            "dosageInstruction": [{"text": "1 tablet once daily on empty stomach"}],
            "authoredOn": "2018-09-10",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Atorvastatin 20mg"},
            "dosageInstruction": [{"text": "1 tablet at bedtime"}],
            "authoredOn": "2016-01-20",
        }},
        {"resource": {
            "resourceType": "MedicationRequest",
            "status": "active",
            "medicationCodeableConcept": {"text": "Pantoprazole 40mg"},
            "dosageInstruction": [{"text": "1 tablet once daily before breakfast"}],
            "authoredOn": "2022-08-05",
        }},

        # ── Lab Observations ─────────────────────────
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "HbA1c"}]},
            "valueQuantity": {"value": 8.9, "unit": "%"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 4.0}, "high": {"value": 7.0}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Fasting Blood Glucose"}]},
            "valueQuantity": {"value": 187, "unit": "mg/dL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 70}, "high": {"value": 100}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Blood Pressure Systolic"}]},
            "valueQuantity": {"value": 152, "unit": "mmHg"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 90}, "high": {"value": 130}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Blood Pressure Diastolic"}]},
            "valueQuantity": {"value": 96, "unit": "mmHg"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 60}, "high": {"value": 85}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "TSH (Thyroid Stimulating Hormone)"}]},
            "valueQuantity": {"value": 6.8, "unit": "mIU/L"},
            "effectiveDateTime": "2026-04-20",
            "referenceRange": [{"low": {"value": 0.4}, "high": {"value": 4.5}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "LDL Cholesterol"}]},
            "valueQuantity": {"value": 142, "unit": "mg/dL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 100}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Total Cholesterol"}]},
            "valueQuantity": {"value": 218, "unit": "mg/dL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 200}}],
            "interpretation": [{"coding": [{"code": "H"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Creatinine"}]},
            "valueQuantity": {"value": 1.1, "unit": "mg/dL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 0.6}, "high": {"value": 1.2}}],
            "interpretation": [{"coding": [{"code": "N"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "eGFR"}]},
            "valueQuantity": {"value": 72, "unit": "mL/min/1.73m²"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 60}, "high": {"value": 120}}],
            "interpretation": [{"coding": [{"code": "N"}]}],
        }},
        {"resource": {
            "resourceType": "Observation",
            "code": {"coding": [{"display": "Haemoglobin"}]},
            "valueQuantity": {"value": 11.8, "unit": "g/dL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 13.5}, "high": {"value": 17.5}}],
            "interpretation": [{"coding": [{"code": "L"}]}],
        }},

        # ── Encounters ───────────────────────────────
        {"resource": {
            "resourceType": "Encounter",
            "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Diabetology & Endocrinology"}]}],
            "period": {"start": "2026-06-01"},
        }},
        {"resource": {
            "resourceType": "Encounter",
            "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Cardiology Follow-up"}]}],
            "period": {"start": "2026-03-15"},
        }},
        {"resource": {
            "resourceType": "Encounter",
            "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Orthopaedics (Right Knee)"}]}],
            "period": {"start": "2025-11-20"},
        }},
        {"resource": {
            "resourceType": "Encounter",
            "status": "finished",
            "type": [{"coding": [{"display": "Emergency — Hypoglycaemia Episode"}]}],
            "period": {"start": "2024-08-07"},
        }},
    ]
}


# ─────────────────────────────────────────────
# Patient 2: Priya Mehta, 29F — Anaemia, PCOS, Hypothyroidism, Anxiety
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_2 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-priya-002",
            "name": [{"given": ["Priya"], "family": "Mehta"}],
            "birthDate": "1995-08-22", "gender": "female"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Iron Deficiency Anaemia"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2022-03-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Polycystic Ovary Syndrome (PCOS)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-07-15"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Hypothyroidism"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2021-01-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Generalised Anxiety Disorder"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2023-05-11"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Ferrous Sulphate 200mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily after meals"}],
            "authoredOn": "2022-03-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Levothyroxine 25mcg"},
            "dosageInstruction": [{"text": "1 tablet once daily on empty stomach"}],
            "authoredOn": "2021-02-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Metformin 500mg"},
            "dosageInstruction": [{"text": "1 tablet once daily with dinner (for PCOS)"}],
            "authoredOn": "2020-08-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Escitalopram 10mg"},
            "dosageInstruction": [{"text": "1 tablet once daily at bedtime"}],
            "authoredOn": "2023-05-20"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Haemoglobin"}]},
            "valueQuantity": {"value": 8.2, "unit": "g/dL"},
            "effectiveDateTime": "2026-06-10",
            "referenceRange": [{"low": {"value": 12.0}, "high": {"value": 16.0}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Ferritin"}]},
            "valueQuantity": {"value": 6, "unit": "ng/mL"},
            "effectiveDateTime": "2026-06-10",
            "referenceRange": [{"low": {"value": 12}, "high": {"value": 150}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "TSH (Thyroid Stimulating Hormone)"}]},
            "valueQuantity": {"value": 7.2, "unit": "mIU/L"},
            "effectiveDateTime": "2026-05-20",
            "referenceRange": [{"low": {"value": 0.4}, "high": {"value": 4.5}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Fasting Insulin"}]},
            "valueQuantity": {"value": 22, "unit": "µIU/mL"},
            "effectiveDateTime": "2026-05-20",
            "referenceRange": [{"low": {"value": 2}, "high": {"value": 18}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Gynaecology (PCOS Follow-up)"}]}],
            "period": {"start": "2026-06-10"}}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Psychiatry (Anxiety Review)"}]}],
            "period": {"start": "2026-04-18"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 3: Ramesh Iyer, 71M — Heart Failure, CKD, Atrial Fibrillation, T2DM
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_3 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-ramesh-003",
            "name": [{"given": ["Ramesh"], "family": "Iyer"}],
            "birthDate": "1954-11-03", "gender": "male"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Congestive Heart Failure (NYHA Class II)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2019-02-14"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Chronic Kidney Disease Stage 3"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-09-01"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Atrial Fibrillation"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2021-05-30"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Type 2 Diabetes Mellitus"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2010-03-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Essential Hypertension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2008-06-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Furosemide 40mg"},
            "dosageInstruction": [{"text": "1 tablet once daily in morning"}],
            "authoredOn": "2019-03-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Bisoprolol 2.5mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2019-03-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Rivaroxaban 20mg"},
            "dosageInstruction": [{"text": "1 tablet once daily with evening meal"}],
            "authoredOn": "2021-06-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Sacubitril/Valsartan 50mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily"}],
            "authoredOn": "2022-01-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Insulin Glargine 20 units"},
            "dosageInstruction": [{"text": "Subcutaneous injection once daily at bedtime"}],
            "authoredOn": "2018-07-01"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "eGFR"}]},
            "valueQuantity": {"value": 38, "unit": "mL/min/1.73m²"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 60}, "high": {"value": 120}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Creatinine"}]},
            "valueQuantity": {"value": 2.4, "unit": "mg/dL"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 0.6}, "high": {"value": 1.2}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "NT-proBNP"}]},
            "valueQuantity": {"value": 1850, "unit": "pg/mL"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 300}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Potassium"}]},
            "valueQuantity": {"value": 5.6, "unit": "mEq/L"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 3.5}, "high": {"value": 5.0}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "HbA1c"}]},
            "valueQuantity": {"value": 8.1, "unit": "%"},
            "effectiveDateTime": "2026-05-20",
            "referenceRange": [{"low": {"value": 4.0}, "high": {"value": 7.0}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Inpatient — Cardiology (Heart Failure Exacerbation)"}]}],
            "period": {"start": "2026-03-10"}}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Nephrology (CKD Review)"}]}],
            "period": {"start": "2026-06-05"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 4: Ananya Das, 45F — Breast Cancer (remission), Osteoporosis, Depression
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_4 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-ananya-004",
            "name": [{"given": ["Ananya"], "family": "Das"}],
            "birthDate": "1980-04-17", "gender": "female"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Breast Cancer (Stage II, in remission post-chemotherapy)"}]},
            "clinicalStatus": {"coding": [{"code": "remission"}]},
            "onsetDateTime": "2022-08-01"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Osteoporosis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2023-11-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Major Depressive Disorder"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2023-01-05"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Chemotherapy-induced Peripheral Neuropathy"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2023-03-20"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Tamoxifen 20mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2023-06-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Alendronate 70mg"},
            "dosageInstruction": [{"text": "1 tablet once weekly on empty stomach"}],
            "authoredOn": "2023-11-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Sertraline 50mg"},
            "dosageInstruction": [{"text": "1 tablet once daily in morning"}],
            "authoredOn": "2023-01-20"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Calcium + Vitamin D3 supplement"},
            "dosageInstruction": [{"text": "1 tablet twice daily with meals"}],
            "authoredOn": "2023-11-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "stopped",
            "medicationCodeableConcept": {"text": "Docetaxel (Chemotherapy)"},
            "dosageInstruction": [{"text": "IV infusion every 3 weeks — course completed"}],
            "authoredOn": "2022-09-01"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "CA 15-3 (Tumour Marker)"}]},
            "valueQuantity": {"value": 18, "unit": "U/mL"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 30}}],
            "interpretation": [{"coding": [{"code": "N"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Bone Mineral Density (T-score)"}]},
            "valueQuantity": {"value": -2.8, "unit": "SD"},
            "effectiveDateTime": "2026-04-10",
            "referenceRange": [{"low": {"value": -1.0}, "high": {"value": 2.5}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Vitamin D (25-OH)"}]},
            "valueQuantity": {"value": 14, "unit": "ng/mL"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 30}, "high": {"value": 100}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Oncology (Remission Follow-up)"}]}],
            "period": {"start": "2026-06-01"}}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Psychiatry (Depression Review)"}]}],
            "period": {"start": "2026-05-12"}}},
    ]
}


# ─────────────────────────────────────────────
# Patient 5: Kavita Reddy, 55F — Rheumatoid Arthritis, Anaemia, Osteoporosis
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_5 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-kavita-005",
            "name": [{"given": ["Kavita"], "family": "Reddy"}],
            "birthDate": "1970-05-12", "gender": "female"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Rheumatoid Arthritis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2012-08-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Anaemia of Chronic Disease"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2014-03-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Osteoporosis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-11-05"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Hypertension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2018-06-14"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Methotrexate 15mg"},
            "dosageInstruction": [{"text": "Once weekly on same day"}],
            "authoredOn": "2013-01-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Folic Acid 5mg"},
            "dosageInstruction": [{"text": "Once daily except Methotrexate day"}],
            "authoredOn": "2013-01-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Hydroxychloroquine 200mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily with meals"}],
            "authoredOn": "2013-01-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Alendronate 70mg"},
            "dosageInstruction": [{"text": "Once weekly on empty stomach"}],
            "authoredOn": "2020-11-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Amlodipine 5mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2018-07-01"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "CRP (C-Reactive Protein)"}]},
            "valueQuantity": {"value": 48, "unit": "mg/L"},
            "effectiveDateTime": "2026-06-10",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 5}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "ESR (Erythrocyte Sedimentation Rate)"}]},
            "valueQuantity": {"value": 78, "unit": "mm/hr"},
            "effectiveDateTime": "2026-06-10",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 20}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Haemoglobin"}]},
            "valueQuantity": {"value": 9.8, "unit": "g/dL"},
            "effectiveDateTime": "2026-06-10",
            "referenceRange": [{"low": {"value": 12.0}, "high": {"value": 16.0}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Bone Mineral Density (T-score)"}]},
            "valueQuantity": {"value": -2.5, "unit": "SD"},
            "effectiveDateTime": "2026-04-01",
            "referenceRange": [{"low": {"value": -1.0}, "high": {"value": 2.5}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Rheumatology Follow-up"}]}],
            "period": {"start": "2026-06-10"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 6: Rohit Verma, 34M — Asthma, Obesity, Allergic Rhinitis
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_6 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-rohit-006",
            "name": [{"given": ["Rohit"], "family": "Verma"}],
            "birthDate": "1991-12-03", "gender": "male"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Moderate Persistent Asthma"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2008-03-15"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Obesity (BMI 34.2)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2019-01-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Allergic Rhinitis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2005-06-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Obstructive Sleep Apnoea"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2022-09-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Budesonide/Formoterol Inhaler 160/4.5mcg"},
            "dosageInstruction": [{"text": "2 puffs twice daily"}],
            "authoredOn": "2020-05-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Salbutamol Inhaler 100mcg"},
            "dosageInstruction": [{"text": "2 puffs as needed for breathlessness"}],
            "authoredOn": "2008-03-20"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Montelukast 10mg"},
            "dosageInstruction": [{"text": "1 tablet once daily at bedtime"}],
            "authoredOn": "2021-02-10"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "FEV1/FVC Ratio (Spirometry)"}]},
            "valueQuantity": {"value": 62, "unit": "%"},
            "effectiveDateTime": "2026-05-20",
            "referenceRange": [{"low": {"value": 75}, "high": {"value": 100}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "BMI"}]},
            "valueQuantity": {"value": 34.2, "unit": "kg/m²"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 18.5}, "high": {"value": 24.9}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Pulmonology (Asthma Review)"}]}],
            "period": {"start": "2026-05-20"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 7: Suresh Pillai, 63M — Liver Cirrhosis, T2DM, Hepatic Encephalopathy
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_7 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-suresh-007",
            "name": [{"given": ["Suresh"], "family": "Pillai"}],
            "birthDate": "1962-07-22", "gender": "male"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Liver Cirrhosis (Child-Pugh Class B)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2018-04-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Type 2 Diabetes Mellitus"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2014-09-05"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Hepatic Encephalopathy (Grade I)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2023-11-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Oesophageal Varices"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-02-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Lactulose 30ml"},
            "dosageInstruction": [{"text": "Twice daily, adjust to 2-3 soft stools/day"}],
            "authoredOn": "2023-11-25"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Rifaximin 550mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily"}],
            "authoredOn": "2023-11-25"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Propranolol 20mg"},
            "dosageInstruction": [{"text": "1 tablet twice daily for variceal prophylaxis"}],
            "authoredOn": "2020-03-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Insulin Regular (sliding scale)"},
            "dosageInstruction": [{"text": "Per sliding scale protocol"}],
            "authoredOn": "2022-01-10"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Albumin"}]},
            "valueQuantity": {"value": 2.6, "unit": "g/dL"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 3.5}, "high": {"value": 5.0}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "INR (Prothrombin Time)"}]},
            "valueQuantity": {"value": 1.9, "unit": ""},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 0.8}, "high": {"value": 1.2}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Bilirubin (Total)"}]},
            "valueQuantity": {"value": 3.8, "unit": "mg/dL"},
            "effectiveDateTime": "2026-06-05",
            "referenceRange": [{"low": {"value": 0.2}, "high": {"value": 1.2}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Hepatology Follow-up"}]}],
            "period": {"start": "2026-06-05"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 8: Meera Nair, 17F — Type 1 Diabetes, Hashimoto's Thyroiditis
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_8 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-meera-008",
            "name": [{"given": ["Meera"], "family": "Nair"}],
            "birthDate": "2008-09-14", "gender": "female"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Type 1 Diabetes Mellitus"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2019-05-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Hashimoto's Thyroiditis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2022-03-08"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Diabetic Ketoacidosis (resolved, 2021)"}]},
            "clinicalStatus": {"coding": [{"code": "resolved"}]},
            "onsetDateTime": "2021-08-12"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Insulin Glargine 18 units"},
            "dosageInstruction": [{"text": "Subcutaneous injection once daily at bedtime"}],
            "authoredOn": "2019-06-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Insulin Aspart (meal-time)"},
            "dosageInstruction": [{"text": "Per carbohydrate ratio — inject before each meal"}],
            "authoredOn": "2019-06-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Levothyroxine 50mcg"},
            "dosageInstruction": [{"text": "1 tablet once daily on empty stomach"}],
            "authoredOn": "2022-03-15"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "HbA1c"}]},
            "valueQuantity": {"value": 9.4, "unit": "%"},
            "effectiveDateTime": "2026-06-01",
            "referenceRange": [{"low": {"value": 4.0}, "high": {"value": 7.0}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "TSH"}]},
            "valueQuantity": {"value": 5.9, "unit": "mIU/L"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 0.4}, "high": {"value": 4.5}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Anti-TPO Antibodies"}]},
            "valueQuantity": {"value": 320, "unit": "IU/mL"},
            "effectiveDateTime": "2026-05-15",
            "referenceRange": [{"low": {"value": 0}, "high": {"value": 34}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Paediatric Endocrinology"}]}],
            "period": {"start": "2026-06-01"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 9: Aditya Banerjee, 49M — CKD Stage 4, Hypertension, Gout
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_9 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-aditya-009",
            "name": [{"given": ["Aditya"], "family": "Banerjee"}],
            "birthDate": "1976-02-28", "gender": "male"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Chronic Kidney Disease Stage 4"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2021-07-15"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Essential Hypertension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2015-03-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Chronic Tophaceous Gout"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2017-09-22"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Renal Anaemia"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2022-04-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Losartan 50mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2021-08-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Febuxostat 40mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2018-01-15"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Erythropoietin 4000 IU"},
            "dosageInstruction": [{"text": "Subcutaneous injection 3 times weekly"}],
            "authoredOn": "2022-05-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Sevelamer 800mg"},
            "dosageInstruction": [{"text": "1 tablet three times daily with meals"}],
            "authoredOn": "2022-04-10"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "eGFR"}]},
            "valueQuantity": {"value": 22, "unit": "mL/min/1.73m²"},
            "effectiveDateTime": "2026-06-08",
            "referenceRange": [{"low": {"value": 60}, "high": {"value": 120}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Creatinine"}]},
            "valueQuantity": {"value": 3.8, "unit": "mg/dL"},
            "effectiveDateTime": "2026-06-08",
            "referenceRange": [{"low": {"value": 0.6}, "high": {"value": 1.2}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Serum Uric Acid"}]},
            "valueQuantity": {"value": 9.2, "unit": "mg/dL"},
            "effectiveDateTime": "2026-06-08",
            "referenceRange": [{"low": {"value": 2.5}, "high": {"value": 7.0}}],
            "interpretation": [{"coding": [{"code": "H"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Haemoglobin"}]},
            "valueQuantity": {"value": 9.1, "unit": "g/dL"},
            "effectiveDateTime": "2026-06-08",
            "referenceRange": [{"low": {"value": 13.5}, "high": {"value": 17.5}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Nephrology (Pre-dialysis Planning)"}]}],
            "period": {"start": "2026-06-08"}}},
    ]
}

# ─────────────────────────────────────────────
# Patient 10: Sunita Gupta, 72F — Parkinson's Disease, Hypertension, Osteoarthritis
# ─────────────────────────────────────────────
SAMPLE_FHIR_BUNDLE_10 = {
    "resourceType": "Bundle", "type": "collection",
    "entry": [
        {"resource": {"resourceType": "Patient", "id": "pt-sunita-010",
            "name": [{"given": ["Sunita"], "family": "Gupta"}],
            "birthDate": "1953-11-30", "gender": "female"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Parkinson's Disease (Hoehn & Yahr Stage 2)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2017-06-10"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Essential Hypertension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2010-04-20"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Bilateral Knee Osteoarthritis"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2019-08-05"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Orthostatic Hypotension"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2020-01-15"}},
        {"resource": {"resourceType": "Condition",
            "code": {"coding": [{"display": "Depression (Parkinson's-related)"}]},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "onsetDateTime": "2019-03-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Levodopa/Carbidopa 100/25mg"},
            "dosageInstruction": [{"text": "1 tablet three times daily (7am, 1pm, 7pm)"}],
            "authoredOn": "2017-07-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Pramipexole 0.5mg"},
            "dosageInstruction": [{"text": "1 tablet three times daily"}],
            "authoredOn": "2019-01-10"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Amlodipine 5mg"},
            "dosageInstruction": [{"text": "1 tablet once daily"}],
            "authoredOn": "2010-05-01"}},
        {"resource": {"resourceType": "MedicationRequest", "status": "active",
            "medicationCodeableConcept": {"text": "Sertraline 50mg"},
            "dosageInstruction": [{"text": "1 tablet once daily in morning"}],
            "authoredOn": "2019-04-01"}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Blood Pressure (Orthostatic — Standing)"}]},
            "valueQuantity": {"value": 88, "unit": "mmHg (systolic)"},
            "effectiveDateTime": "2026-06-12",
            "referenceRange": [{"low": {"value": 100}, "high": {"value": 130}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Observation",
            "code": {"coding": [{"display": "Vitamin B12"}]},
            "valueQuantity": {"value": 178, "unit": "pg/mL"},
            "effectiveDateTime": "2026-06-12",
            "referenceRange": [{"low": {"value": 200}, "high": {"value": 900}}],
            "interpretation": [{"coding": [{"code": "L"}]}]}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Neurology (Parkinson's Review)"}]}],
            "period": {"start": "2026-06-12"}}},
        {"resource": {"resourceType": "Encounter", "status": "finished",
            "type": [{"coding": [{"display": "Outpatient — Psychiatry (Depression in PD)"}]}],
            "period": {"start": "2026-04-20"}}},
    ]
}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
