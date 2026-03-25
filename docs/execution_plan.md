# Execution Plan

## Phase 0

- configure official CMS Grouper access
- build version-to-effective-date mapping
- validate wrapper against known cases

## Phase 1

- ingest encounter-level coded data
- generate teacher labels through Grouper
- create leakage-safe train, validation, and test splits
- train a cheap structured baseline

## Phase 2

- benchmark optional SLM only if baseline misses target on incomplete-input use case
- use QLoRA on a small instruction model
- constrain outputs and compare against baseline calibration

## Phase 3

- deploy hybrid inference policy
- route complete coded cases to Grouper
- route incomplete cases to model with abstention

## Phase 4

- monitor per-MDC performance
- detect release drift and code-set drift
- lock model artifacts to Grouper release
