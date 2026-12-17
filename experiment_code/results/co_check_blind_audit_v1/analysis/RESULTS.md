# Co-check blinded audit: offline result

- Run status: `STOPPED_TECHNICAL_STOP`.
- Prepared sample: 48 unique qids; benchmark successes 0/96; benchmark attempts 0.
- Calibration: 1/16 verified responses, 0 wrong well-formed control verdicts; status `INCOMPLETE_TECHNICAL_STOP`.
- Attempts: 3; technical error attempts 2, recovered errors 0, unresolved requests 1.

## Completed calibration controls

| Control | Model | Expected | Observed | Matches expected |
|---|---|---|---|---|
| cal01 | MiniMax-M3 | yes | yes | True |

## Technical stop evidence

| Audit ID | Model | Attempt | Reason | Recovered |
|---|---|---:|---|---|
| cal01 | glm-5.2 | 1 | provider InvalidSubscription | False |
| cal01 | glm-5.2 | 2 | provider InvalidSubscription | False |

No D/P/N result table is produced. Calibration is not passed unless all 16 required responses match their controls. A technical stop is not evidence of semantic failure; the prepared 48-case audit cannot be interpreted as completed.

Calibration/technical coverage only. No completed benchmark inference or D/P/N decision table; prepared cases remain unevaluated or incomplete.

This offline analysis issued no API requests, changed no historical answer/score, and does not validate B2. Raw evidence retains provider details; this report exposes only sanitized error categories.
