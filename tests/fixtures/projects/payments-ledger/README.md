# Payments Ledger

[![build](https://img.shields.io/badge/build-passing-green.svg)](https://ci.example.test)

A double-entry ledger service that reconciles card payments in near real time.

## Stack

- Python 3.12 and FastAPI for the HTTP API
- Postgres for the ledger, with Alembic migrations
- Kafka consumers for settlement events

## Results

- Cut nightly reconciliation from 4 hours to 15 minutes.
- Handles 2,000 settlement events per second in load tests.

## Running it

```bash
docker compose up
export LEDGER_API_KEY=not-a-real-key
```
