# Architecture

## Correct task definition

MS-DRG assignment is not a single-code mapping problem. The clinically and operationally correct task is:

- final coded encounter -> exact MS-DRG through CMS Grouper
- incomplete or concurrent encounter -> probable MS-DRG candidates with confidence and abstention

## System design

```mermaid
flowchart LR
    A[Encounter] --> B{Complete coded input?}
    B -->|Yes| C[CMS MCE and Grouper]
    C --> D[Final DRG]
    B -->|No| E[Feature Builder]
    E --> F[Baseline Classifier or Optional SLM]
    F --> G[Top-k DRGs and confidence]
    G --> H{Policy and confidence checks}
    H -->|Pass| I[Provisional DRG]
    H -->|Fail| J[Abstain]
    I --> K[Final coding]
    J --> K
    K --> C
```

## Core rule

The CMS Grouper remains the source of truth for all final reimbursable MS-DRG outputs.

## Modeling target

Recommended primary target:

- direct DRG classification with top-k output

Recommended auxiliary targets:

- MDC
- DRG severity tier where clinically applicable

## Guardrails

- hard version binding by discharge date
- abstain on missing core fields
- no final DRG from model when complete coded input is available
- all final outputs must be reproducible through the Grouper
