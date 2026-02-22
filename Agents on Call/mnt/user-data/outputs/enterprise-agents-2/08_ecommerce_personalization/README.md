# 🛍️ E-Commerce Conversion & Personalisation Agent

## What It Does

A real-time e-commerce intelligence engine that classifies purchase intent, generates personalised product recommendations, builds optimal bundles, applies dynamic pricing, and orchestrates abandoned cart recovery — with GDPR/CCPA compliance and bias monitoring built in.

```
Customer Session Event (click, add-to-cart, hover, exit)
              │
              ▼
  ┌───────────────────────────┐
  │  Intent Classifier        │  ← Groq (local, real-time <100ms)
  │  (Groq — local/real-time) │    browsing → researching → comparing
  │                           │    → ready_to_buy → cart_hesitant → abandoned
  └──────────┬────────────────┘
             │
    ┌────────┴───────────────────────────────────┐
    │                                            │
    ▼                                            ▼
┌───────────────────────────┐      ┌─────────────────────────────┐
│  Product Recommendations  │      │  Revenue Optimisation        │
│                           │      │  (OpenAI GPT-4o tools)       │
│  ① Semantic Similarity    │      │                              │
│    (sentence-transformers)│      │  ① Bundle Builder            │
│  ② Collaborative Filter   │      │    - Optimal bundle price    │
│    (sklearn cosine sim)   │      │    - Margin-aware discounts  │
└───────────┬───────────────┘      │  ② Dynamic Pricing           │
            │                      │    - Inventory-based         │
            │                      │    - Segment-aware           │
            └─────────┬────────────┘
                      │
                      ▼
          ┌───────────────────────────┐
          │  Governance Gate          │  >20% discount → human approval
          │  GDPR/CCPA consent check  │  Bias monitoring for recs
          │  Discount approval >20%   │  Audit trail every action
          └───────────┬───────────────┘
                      │
                      ▼
  ┌───────────────────────────────────────────┐
  │  Conversational Personalisation (Claude)  │
  │  - Segment-matched tone & copy            │
  │  - VIP concierge vs Bargain Hunter deal   │
  │  - Cart hesitant: social proof + urgency  │
  └───────────────────────────────────────────┘
                      │
    ┌─────────────────┴────────────────────────┐
    │  Abandoned Cart Recovery (if triggered)  │
    │  - Channel: email/SMS/push/retarget      │
    │  - Segment-based discount tiers          │
    │  - Expected recovery rate forecast       │
    └──────────────────────────────────────────┘
  + A/B Test Analyser (scipy chi-squared)
```

## External Libraries

| Library | Purpose | Install |
|---|---|---|
| **sentence-transformers** | Semantic product similarity embeddings | `pip install sentence-transformers` |
| **scikit-learn** | Collaborative filtering cosine similarity | `pip install scikit-learn` |
| **scipy.stats** | A/B test chi-squared significance | `pip install scipy` |
| **NumPy / Pandas** | Behavioural feature engineering | `pip install numpy pandas` |

Both sentence-transformers and scikit-learn degrade gracefully with keyword/random fallbacks.

## Model Stack

| Role | Model | Why |
|---|---|---|
| Intent classification | Groq Llama 3.3 | Sub-100ms latency, PII stays local |
| Bundle + pricing optimisation | OpenAI GPT-4o | Multi-objective revenue reasoning |
| Customer-facing copy | Claude 3.5 Sonnet | Warm, segment-aware personalisation |
| Product similarity | sentence-transformers | Local, no API cost |
| Collaborative filtering | sklearn (local) | Transaction data never leaves |

## Governance & Compliance

- **GDPR/CCPA**: `gdpr_consent=False` blocks all personalisation — no exceptions
- **Discount approval**: `>20%` requires human ops approval before sending
- **Bias monitoring**: Flags if high-price recommendations served to low-LTV customers
- **Audit trail**: Every recommendation, message, and recovery action is logged

## Key Metrics Driven

- **AOV** (Average Order Value) → Bundle offers + upsell recommendations
- **Conversion rate** → Intent-matched CTA copy + urgency levers
- **Cart recovery rate** → Segment-tiered discounts via right channel
- **LTV** → Loyalty-aware personalisation, VIP concierge treatment

## Setup

```bash
pip install openai anthropic groq numpy pandas scipy scikit-learn sentence-transformers

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

## Run

```bash
python ecommerce_agent.py
```

Three sessions are simulated:
1. VIP customer with items in cart (desktop)
2. New visitor from Instagram (mobile)
3. At-risk customer with abandoned cart ($919)

Plus an A/B test significance analysis.

## Extending to Production

1. **Shopify**: Use Shopify Admin API + Webhooks for real session events
2. **Adobe Commerce**: Replace mock catalogue with Adobe Commerce GraphQL
3. **Real embeddings**: Generate product embeddings offline, store in Pinecone/Weaviate
4. **Real collaborative filter**: Train on Snowflake/BigQuery purchase history
5. **Email delivery**: Integrate SendGrid/Klaviyo for actual recovery emails
6. **Segment integration**: Consume real customer segments from Segment.io
