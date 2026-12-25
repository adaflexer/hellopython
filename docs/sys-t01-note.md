# SYS-T01 Open-Window Shutoff — 120s → 60s (test note)

**Purpose:** this file exists to exercise the governed GitHub PR flow on the safe
demo repository `adaflexer/hellopython`. It is documentation only.

**Requirement:** `REQ-E0AE463F` — SYS-T01 Open-Window Shutoff (Home Thermostat Lessons)

| Field | Value |
|---|---|
| Artifact ID | REQ-E0AE463F |
| UUID | 01a2abaa-8499-7b50-a0ab-9a9e4e78e8fe |
| Title (current) | SYS-T01 Open-Window Shutoff (≤2m) |
| Domain | SYSTEM |
| ASIL | QM |
| Priority | HIGH |
| Safety relevant | true |
| Verification | ANALYSIS + TEST |

## Change under test

The open-window shutoff timeout is tightened from **120s to 60s**.

## Where 120s appears

The value is expressed in four places, all of which must move together:

1. `title` — "SYS-T01 Open-Window Shutoff (≤2m)"
2. `acceptance_criteria[0]` — "Heating relay transitions to OFF within 120s of sustained open-window state."
3. `description.text` prose — "disable heating within `120s`"
4. `description.text` mermaid — `OpenWindowAlert --> HeatingOff : elapsed <= 120s`

## Impact

- Direct dependent: `REQ-2F816BD7` STK-T01 "Save Heating Energy" (STAKEHOLDER, QM, via `DERIVES_FROM`)
- No indirect dependents returned.

## Scope warning — no implementation in this repository

`adaflexer/hellopython` is an image-classifier project (flowers). It contains no
thermostat, window-sensing, relay, or timing code, and no file expressing this
requirement. **This PR carries documentation only.** The behavioural change must
land in the thermostat firmware repository; it cannot be implemented or verified
here.

## Open gaps

- No test artifacts exist in the project, so the tightened value is not covered
  by any test case.
- No architecture artifacts exist, so there is no element to re-verify against.
- `safety_relevant: true` conflicts with ASIL QM and should be resolved alongside
  the value change.
- Acceptance criterion wording does not define when the timing clock starts; the
  debounce rule (OPEN for ≥ 10 s) appears only in the description prose.
