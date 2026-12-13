# Domain Docs

## Layout

This repo uses a single-context layout, relative to the `ml_lab` Git root:

- `GLOSSARY.md`: shared domain vocabulary.
- `docs/adr/`: architectural decision records.

## Before exploring the codebase

Read `GLOSSARY.md` and ADRs in `docs/adr/` that touch the area you are about to work in.

If either path is absent, proceed silently. Create domain docs lazily through `/domain-modeling` when terms or decisions are resolved.

## Use the glossary's vocabulary

When naming a domain concept in an issue, refactor proposal, hypothesis, or test, use the glossary's defined term and preferred vocabulary.

If a concept is missing, reconsider whether it belongs to the project or note the gap for `/domain-modeling`.

## Flag ADR conflicts

If a proposal contradicts an existing ADR, name the ADR and explain why the decision should be reopened.
