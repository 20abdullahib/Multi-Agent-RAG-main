# Project Overview

> Working title: **Freelance Market Assistant** (placeholder - the project has no official name yet)

## Mission

**Build an AI-powered assistant that helps Arabic and English-speaking freelancers understand the real freelance job market, find the right jobs for their skills, and win them** - by turning real, legally-collected job-post data into market insights, bilingual job matching, ask-the-market answers with visible sources, and ready-to-send, automatically reviewed proposals.

## The Problem

Freelancers - and Arabic-speaking freelancers in particular - face an English-dominated market:

- They do not know which skills are most in demand, which are rising, or what a fair price looks like.
- Job posts are scattered across sources and languages; matching a profile to the right jobs is manual and slow.
- Questions about the market ("What do clients ask for in logo design jobs?") are hard to answer from raw data.
- Writing winning proposals in a second language is difficult, and job posts often hide screening instructions that are easy to miss.

## Who It Is For

Freelancers who work across Arabic and English and want data-backed help finding and winning jobs.

## What the Product Does

1. **Market insights** - charts and answers built from a real dataset of 1,000+ job posts (English + Arabic): most requested skills, rising skills (last 4 weeks vs. the 4 before), typical budget per skill, jobs and budgets by client country, and a low/fair/high price verdict for any skill.
2. **Bilingual job matching** - given a freelancer profile, return the most relevant jobs; an Arabic profile also finds English jobs and the other way around.
3. **Ask-the-market chat** - ask questions in plain Arabic or English, see which jobs each answer came from, and keep the conversation going with follow-up questions.
4. **Proposal writing** - paste a job post and get: an analysis (skills, deliverables, difficulty, estimated hours, red flags, hidden screening instructions), a 0-10 fit score with reasons, a market-based price verdict, and a ready-to-send proposal built on the freelancer's real past projects - checked by a separate reviewer step against clear rules.

## How It Works (at a glance)

```
[1] Market Data  ->  [2] RAG & Memory  ->  [3] AI Agents  ->  [4] App  ->  [5] Deploy & Monitor
 (real job posts)     (bilingual search,      (analysis, fit        (profile, insights,     (public link, logs,
  clean dataset)       chat with sources)     score, proposals)      find jobs, chat)        secrets kept safe)
```

- **Market Data** - collects real job posts from legal sources (official APIs and public data, e.g. Freelancer.com's public API), cleans them into one shared format, and refreshes on demand.
- **RAG & Memory** - indexes the data for cross-language retrieval, powers the ask-the-market chat with sources and conversation memory, and fetches the freelancer's own past projects as proposal material.
- **AI Agents** - analyze the job, score the fit, call the market-price tool, write the proposal, and run a reviewer step that can demand a rewrite.
- **App** - one interface for everything (profile, insights, find jobs, chat, proposal), with correct right-to-left Arabic rendering.
- **Deploy & Monitor** - free hosting, keys kept out of the code, and logging of every AI call.

## Guiding Principles

- **Real and legal data only** - official APIs, public datasets, or public pages whose terms allow it. No account logins, no bypassing blocks, no scraping Upwork.
- **Arabic + English are first-class** - the data, the search, and the answers work in both languages.
- **Free and open-source tools, free-tier LLMs** - and everything must run on a normal laptop CPU.
- **Modular by design** - each part is a Python function with a clear input/output, and simple fake versions exist from day 1 so no one waits on anyone else.
- **Grounded, never invented** - answers always show their sources; jobs and experience are never fabricated.
- **Secrets stay secret** - API keys and database URLs live only in `.env` (gitignored), never in code or documentation.

## What Success Looks Like

- The dataset rebuilds with one command, and every market-analysis function works on it.
- At least 8 of 10 relevance tests return useful jobs/examples, every answer shows its sources, and no answer invents jobs.
- The reviewer step catches a deliberately bad proposal draft.
- Someone outside the team opens the public link and completes the full flow: profile, insights, find jobs, ask, proposal.

## Configuration & Credentials

| Component | Purpose | Where it lives |
|-----------|---------|----------------|
| PostgreSQL (Supabase) | Shared store for the job dataset and related data | `.env` only (connection string) |
| OpenAI-compatible LLM gateway | LLM calls for analysis, RAG answers, and proposals | `.env` only (base URL + API key) |

> Keys and connection strings are never committed and never appear in documentation. If a credential has been shared in chat or code, rotate it.

---

*This overview describes the mission and shape of the project. Detailed task specifications, schedules, and team roles live outside this document.*